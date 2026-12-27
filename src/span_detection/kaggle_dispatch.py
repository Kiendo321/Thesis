"""Self-extracting Kaggle GPU dispatcher with wave execution, auto-promotion & anti-429 pacing.

Packages `src/span_detection/`, `experiments/configs/`, and `split_manifest.json` into a
single base64(tar.gz) payload inside `kaggle_job/run_kaggle.py` (or `.ipynb`), checks
`kaggle quota`, paces `SaveKernel` calls (`50s` queue wait + `30s` post-delete wait),
backs off immediately on HTTP 429 (never hammering), streams live logs, and downloads
ONLY JSON/JSONL/log results (never checkpoints or HF cache).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any


QUOTA_EXIT_CODE = 42
RATE_LIMIT_EXIT_CODE = 4
DEFAULT_OWNER = "kingstar123"


def _sanitize_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:44]


def build_code_bundle_b64(repo_root: Path) -> tuple[str, int]:
    """Pack src/span_detection/, experiments/configs/, and split_manifest.json into base64(tar.gz)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        src_init = repo_root / "src" / "__init__.py"
        if src_init.exists():
            tf.add(str(src_init), arcname="src/__init__.py")
        else:
            ti = tarfile.TarInfo("src/__init__.py")
            ti.size = 0
            tf.addfile(ti, io.BytesIO(b""))

        span_dir = repo_root / "src" / "span_detection"
        for path in sorted(span_dir.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(repo_root).as_posix()
            tf.add(str(path), arcname=rel)

        cfg_dir = repo_root / "experiments" / "configs"
        for path in sorted(cfg_dir.glob("span_*.yaml")):
            rel = path.relative_to(repo_root).as_posix()
            tf.add(str(path), arcname=rel)

        manifest = repo_root / "data" / "eval" / "span_detection" / "split_manifest.json"
        if manifest.exists():
            tf.add(str(manifest), arcname="data/eval/span_detection/split_manifest.json")

    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), len(raw)


def _render_kaggle_script(bundle_b64: str, jobs: list[dict[str, Any]], run_tag: str) -> str:
    jobs_json = json.dumps(jobs, ensure_ascii=False, indent=2)
    return f'''"""Auto-generated self-extracting Kaggle GPU runner for CrossSpan-mmBERT ({run_tag})."""
import base64
import io
import json
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

WORK_DIR = Path("/tmp/thesis_work")
RESULTS_DIR = Path("/kaggle/working/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

BUNDLE_B64 = "{bundle_b64}"
JOBS = json.loads({json.dumps(jobs_json)})

_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _LOCK:
        print(f"[{{time.strftime('%H:%M:%S')}}] {{msg}}", flush=True)


def extract_bundle() -> None:
    raw = base64.b64decode(BUNDLE_B64.encode("ascii"))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(path=str(WORK_DIR))
    log(f"Extracted bundle ({{len(raw)/1024:.1f}} KB) to {{WORK_DIR}}")


def ensure_packages() -> None:
    import importlib.metadata as im
    pkgs = []
    need_tf = False
    try:
        tf_ver = im.version("transformers")
        parts = [int(x) for x in tf_ver.split(".")[:2] if x.isdigit()]
        major = parts[0] if len(parts) >= 1 else 0
        minor = parts[1] if len(parts) >= 2 else 0
        if not ((major == 4 and minor >= 48) or (4 < major < 5)):
            need_tf = True
            log(f"transformers={{tf_ver}} outside [4.48, 5.0) -> reinstalling")
        else:
            log(f"transformers={{tf_ver}} OK (checked via metadata)")
    except Exception as exc:
        need_tf = True
        log(f"transformers metadata check failed ({{exc}}) -> installing")

    if need_tf:
        pkgs.append("transformers>=4.48.0,<5.0.0")
    for dist_name, spec in [
        ("PyYAML", "pyyaml"),
        ("datasets", "datasets>=3.0.0"),
        ("accelerate", "accelerate>=1.0.0"),
        ("safetensors", "safetensors"),
        ("scikit-learn", "scikit-learn"),
        ("scipy", "scipy"),
        ("pyarrow", "pyarrow"),
    ]:
        try:
            im.version(dist_name)
        except Exception:
            pkgs.append(spec)

    if pkgs:
        log(f"Installing missing/pinned packages (no pre-import): {{pkgs}}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def detect_gpu() -> dict:
    import torch
    n_gpu = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if n_gpu > 0 else "CPU"
    cap = torch.cuda.get_device_capability(0) if n_gpu > 0 else (0, 0)
    bf16_native = bool(n_gpu > 0 and cap[0] >= 8 and torch.cuda.is_bf16_supported())
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if n_gpu > 0 else 0.0
    disk = shutil.disk_usage("/tmp")
    info = {{
        "n_gpu": n_gpu,
        "gpu_name": name,
        "capability": list(cap),
        "vram_gb": round(vram_gb, 2),
        "bf16_native": bf16_native,
        "amp_mode": "bf16" if bf16_native else ("fp16" if n_gpu > 0 else "fp32"),
        "tmp_free_gb": round(disk.free / 1e9, 1),
        "torch": torch.__version__,
    }}
    log(f"Hardware: {{json.dumps(info)}}")
    return info


def prepare_data() -> None:
    ps_raw = WORK_DIR / "data" / "raw" / "psiloqa" / "train.parquet"
    rt_raw = WORK_DIR / "data" / "raw" / "ragtruth" / "train.parquet"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK_DIR)
    if not (ps_raw.exists() and rt_raw.exists()):
        log("Downloading raw PsiloQA & RAGTruth snapshots...")
        subprocess.run(
            [sys.executable, "-m", "src.span_detection.download_and_audit"],
            cwd=str(WORK_DIR), env=env, check=True,
        )
    ps_pilot = WORK_DIR / "data" / "eval" / "span_detection" / "psiloqa_train_pilot.jsonl"
    rt_pilot = WORK_DIR / "data" / "eval" / "span_detection" / "ragtruth_train_pilot.jsonl"
    if not (ps_pilot.exists() and rt_pilot.exists()):
        log("Preparing deterministic anti-leakage splits...")
        subprocess.run(
            [sys.executable, "-m", "src.span_detection.data"],
            cwd=str(WORK_DIR), env=env, check=True,
        )
    log("Data ready.")


def prefetch_backbone(backbone_name: str = "jhu-clsp/mmBERT-base") -> None:
    """Populate /tmp/hf_cache in a fresh subprocess so downgraded transformers 4.x loads cleanly."""
    log(f"Prefetching tokenizer & model weights for {{backbone_name}} (fresh subprocess)...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK_DIR)
    code = (
        "import transformers; "
        "v = transformers.__version__; "
        "print('SUBPROC transformers=' + v, flush=True); "
        "assert int(v.split('.')[0]) < 5, 'Unexpected transformers ' + v; "
        "from transformers import AutoModel, AutoTokenizer; "
        "AutoTokenizer.from_pretrained('" + backbone_name + "', use_fast=True); "
        "AutoModel.from_pretrained('" + backbone_name + "', attn_implementation='sdpa'); "
        "print('PREFETCH_OK', flush=True)"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    log(f"Prefetch output: {{res.stdout.strip().replace(chr(10), ' | ')}}")


def _primary_metric_from_json(path: Path, dataset: str) -> float:
    d = json.loads(path.read_text(encoding="utf-8"))
    bv = d.get("best_val") or d.get("final_val") or {{}}
    td = bv.get("tuned_dev", {{}})
    if dataset == "psiloqa":
        return float(td.get("mean_iou", -1.0))
    return float(td.get("span_f1", -1.0))


def resolve_job_config(job: dict, completed_by_tag: dict) -> dict:
    """Resolve auto_select_from jobs using completed prior-wave dev JSONs."""
    if not job.get("auto_select_from"):
        return job
    ds = job["dataset"]
    rank = int(job.get("select_rank", 0))
    candidates = []
    for src_tag in job["auto_select_from"]:
        rec = completed_by_tag.get(src_tag)
        if not rec or not rec.get("has_json"):
            continue
        p = RESULTS_DIR / f"{{src_tag}}.json"
        if not p.exists():
            continue
        try:
            score = _primary_metric_from_json(p, ds)
            candidates.append((score, src_tag, rec["config"], rec.get("layer_lr_decay")))
        except Exception as exc:
            log(f"Auto-select skip {{src_tag}}: {{exc}}")
    candidates.sort(key=lambda x: x[0], reverse=True)
    resolved = dict(job)
    if len(candidates) > rank:
        sc, src_tag, cfg_path, llrd = candidates[rank]
        resolved["config"] = cfg_path
        if llrd is not None:
            resolved["layer_lr_decay"] = llrd
        resolved["selected_from"] = src_tag
        resolved["selected_score"] = round(sc * 100, 3)
        log(f"AUTO-SELECT {{job['tag']}} rank={{rank}} -> {{src_tag}} ({{cfg_path}}, dev={{sc*100:.2f}}%, llrd={{llrd}})")
    else:
        fb = job.get("fallback_config") or job.get("config")
        resolved["config"] = fb
        resolved["selected_from"] = "fallback"
        log(f"AUTO-SELECT {{job['tag']}} rank={{rank}} fallback -> {{fb}}")
    return resolved


def run_one_job(job: dict, gpu_id: int | None, default_bs: int, default_ga: int) -> dict:
    tag = job["tag"]
    out_json = RESULTS_DIR / f"{{tag}}.json"
    out_preds = RESULTS_DIR / f"{{tag}}_dev_preds.jsonl"
    cmd = [
        sys.executable, "-m", "src.span_detection.train",
        "--dataset", job["dataset"],
        "--config", job["config"],
        "--mode", job.get("mode", "pilot"),
        "--seed", str(job.get("seed", 42)),
        "--batch_size", str(job.get("batch_size", default_bs)),
        "--grad_accum", str(job.get("grad_accum", default_ga)),
        "--max_length", str(job.get("max_length", 1536)),
        "--output_json", str(out_json),
        "--save_dev_preds", str(out_preds),
    ]
    if job.get("epochs") is not None:
        cmd += ["--epochs", str(job["epochs"])]
    if job.get("layer_lr_decay") is not None:
        cmd += ["--layer_lr_decay", str(job["layer_lr_decay"])]
    if job.get("max_steps") is not None:
        cmd += ["--max_steps", str(job["max_steps"])]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(WORK_DIR)
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    t0 = time.time()
    eff_bs = int(job.get("batch_size", default_bs))
    log(f"START [wave={{job.get('wave', 1)}} gpu={{gpu_id}}] {{tag}}: cfg={{job['config']}} mode={{job.get('mode', 'pilot')}} bs={{eff_bs}}")
    log_file = RESULTS_DIR / f"{{tag}}.log"
    with log_file.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(WORK_DIR), env=env, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0 and eff_bs > 2:
        err_txt = log_file.read_text(encoding="utf-8", errors="ignore").lower()
        if "out of memory" in err_txt or "cuda oom" in err_txt:
            log(f"OOM detected on {{tag}} (bs={{eff_bs}}) -> retrying once with bs=2, grad_accum=8")
            retry_cmd = []
            skip_next = False
            for tok in cmd:
                if skip_next:
                    skip_next = False
                    continue
                if tok in ("--batch_size", "--grad_accum"):
                    skip_next = True
                    continue
                retry_cmd.append(tok)
            retry_cmd += ["--batch_size", "2", "--grad_accum", "8"]
            with log_file.open("a", encoding="utf-8") as lf:
                lf.write("\\n=== OOM RETRY bs=2 ga=8 ===\\n")
                proc = subprocess.run(retry_cmd, cwd=str(WORK_DIR), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = round(time.time() - t0, 1)

    summary = {{
        "tag": tag,
        "wave": int(job.get("wave", 1)),
        "dataset": job["dataset"],
        "mode": job.get("mode", "pilot"),
        "config": job["config"],
        "layer_lr_decay": job.get("layer_lr_decay"),
        "selected_from": job.get("selected_from"),
        "gpu_id": gpu_id,
        "rc": proc.returncode,
        "elapsed_sec": dt,
        "has_json": out_json.exists(),
        "has_preds": out_preds.exists(),
    }}
    if out_json.exists():
        try:
            d = json.loads(out_json.read_text(encoding="utf-8"))
            bv = d.get("best_val") or d.get("final_val") or {{}}
            if job["dataset"] == "psiloqa":
                summary["best_metric"] = round(bv.get("tuned_dev", {{}}).get("mean_iou", 0.0) * 100, 3)
                summary["tok_metric"] = round(bv.get("tok_only_tuned_dev", {{}}).get("mean_iou", 0.0) * 100, 3)
            else:
                summary["best_metric"] = round(bv.get("tuned_dev", {{}}).get("span_f1", 0.0) * 100, 3)
                summary["tok_metric"] = round(bv.get("tok_only_tuned_dev", {{}}).get("span_f1", 0.0) * 100, 3)
            summary["best_epoch"] = d.get("best_epoch")
            summary["fuse_alpha"] = bv.get("fuse_alpha")
            summary["peak_vram_gb"] = d.get("peak_vram_gb")
            summary["layer_lr_decay"] = d.get("layer_lr_decay")
        except Exception as exc:
            summary["parse_err"] = str(exc)
    else:
        tail = log_file.read_text(encoding="utf-8", errors="ignore")[-1200:]
        log(f"FAIL {{tag}} (rc={{proc.returncode}}, {{dt}}s) tail:\\n{{tail}}")
    log(f"DONE  [wave={{summary['wave']}} gpu={{gpu_id}}] {{tag}} rc={{proc.returncode}} t={{dt}}s best={{summary.get('best_metric')}}% tok={{summary.get('tok_metric')}}% alpha={{summary.get('fuse_alpha')}}")
    return summary


def main() -> None:
    os.chdir(str(WORK_DIR))
    extract_bundle()
    ensure_packages()
    hw = detect_gpu()
    if hw["n_gpu"] == 0:
        log("FATAL: No CUDA GPU attached (n_gpu=0). Aborting immediately with exit code 99.")
        sys.exit(99)
    prepare_data()
    prefetch_backbone()

    is_t4 = "T4" in hw["gpu_name"].upper()
    default_bs = 4 if is_t4 else 8
    default_ga = 4 if is_t4 else 2

    waves: dict[int, list[dict]] = {{}}
    for j in JOBS:
        w = int(j.get("wave", 1))
        waves.setdefault(w, []).append(j)

    manifest_path = RESULTS_DIR / "run_manifest.json"
    completed = []
    completed_by_tag = {{}}

    for wave_id in sorted(waves.keys()):
        raw_wave_jobs = waves[wave_id]
        wave_jobs = [resolve_job_config(j, completed_by_tag) for j in raw_wave_jobs]
        max_workers = 2 if (is_t4 and hw["n_gpu"] >= 2 and len(wave_jobs) >= 2) else 1
        log(f"=== WAVE {{wave_id}}: {{len(wave_jobs)}} jobs, max_workers={{max_workers}} (bs={{default_bs}}, ga={{default_ga}}) ===")

        if max_workers == 1:
            for job in wave_jobs:
                res = run_one_job(job, 0, default_bs, default_ga)
                completed.append(res)
                completed_by_tag[res["tag"]] = res
                manifest_path.write_text(json.dumps({{"hardware": hw, "jobs": completed}}, indent=2), encoding="utf-8")
        else:
            gpu_q = queue.Queue()
            gpu_q.put(0)
            gpu_q.put(1)

            def _worker(job: dict) -> dict:
                gid = gpu_q.get()
                try:
                    return run_one_job(job, gid, default_bs, default_ga)
                finally:
                    gpu_q.put(gid)

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_worker, j) for j in wave_jobs]
                for fut in as_completed(futs):
                    res = fut.result()
                    completed.append(res)
                    completed_by_tag[res["tag"]] = res
                    with _LOCK:
                        manifest_path.write_text(json.dumps({{"hardware": hw, "jobs": completed}}, indent=2), encoding="utf-8")

    ok = sum(1 for r in completed if r["rc"] == 0 and r["has_json"])
    log(f"ALL_JOBS_DONE: {{ok}}/{{len(JOBS)}} succeeded.")
    if ok == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
'''


def _run_cli(cmd: list[str], timeout: int = 120) -> tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, out.strip()


def _check_gpu_quota() -> float | None:
    """Return remaining GPU hours via `kaggle quota --format json`, or None if unavailable."""
    rc, out = _run_cli(["uv", "run", "kaggle", "quota", "--format", "json"], timeout=30)
    if rc != 0 or not out:
        return None
    try:
        data = json.loads(out)
        rows = data if isinstance(data, list) else data.get("quotas", data.get("resources", []))
        for row in rows:
            name = str(row.get("resource", row.get("name", ""))).upper()
            if name == "GPU":
                rem_raw = str(row.get("remaining", "")).replace("h", "").strip()
                return float(rem_raw)
    except Exception:
        pass
    # Fallback plain-text parse
    for line in out.splitlines():
        if line.strip().upper().startswith("GPU"):
            m = re.findall(r"([0-9]+\.[0-9]+)h", line)
            if len(m) >= 2:
                return float(m[1])
    return None


def _fetch_raw_status(owner: str, slug: str) -> dict[str, Any]:
    token = os.environ.get("KAGGLE_API_TOKEN", "")
    if not token:
        return {}
    url = f"https://www.kaggle.com/api/v1/kernels/status?userName={owner}&kernelSlug={slug}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def _is_quota_error(text: str) -> bool:
    low = text.lower()
    keywords = (
        "maximum weekly gpu",
        "gpu quota",
        "out of gpu",
        "exceeded your gpu",
        "weekly limit",
        "weekly gpu quota",
    )
    return any(k in low for k in keywords)


def _is_rate_limit_error(text: str) -> bool:
    low = text.lower()
    return ("429" in low) or ("too many requests" in low) or ("rate limit" in low)


def _delete_kernel(ref: str) -> None:
    rc, out = _run_cli(["uv", "run", "kaggle", "kernels", "delete", "-y", ref], timeout=60)
    print(f"  [delete {ref}] rc={rc} {out[:160]}", flush=True)


def _status_str(ref: str, owner: str, slug: str) -> tuple[str, str]:
    raw = _fetch_raw_status(owner, slug)
    status = str(raw.get("status") or "")
    fail_msg = str(raw.get("failureMessage") or "")
    if status:
        return status.upper(), fail_msg
    rc, out = _run_cli(["uv", "run", "kaggle", "kernels", "status", ref], timeout=45)
    low = out.lower()
    for tok in ("running", "queued", "complete", "error", "cancelacknowledged", "cancelled"):
        if tok in low:
            status = tok
            break
    return status.upper(), out


def _print_live_log_tail(ref: str, n_lines: int = 6) -> None:
    rc, out = _run_cli(["timeout", "8", "uv", "run", "kaggle", "kernels", "logs", ref, "-f"], timeout=20)
    if not out.strip() or "log is empty" in out.lower():
        rc, out = _run_cli(["uv", "run", "kaggle", "kernels", "logs", ref], timeout=45)
    if out.strip():
        lines = [ln for ln in out.splitlines() if ln.strip()]
        tail = lines[-n_lines:]
        for ln in tail:
            print(f"    | {ln[:180]}", flush=True)


def _monitor_and_pull(
    active_ref: str,
    active_slug: str,
    out_dir: Path,
    owner: str,
    run_poll_sec: int = 30,
    monitor_max_sec: int = 420,
    initial_status: str = "RUNNING",
) -> int:
    repo_root = Path.cwd()
    st = initial_status
    waited = 0
    poll_count = 0
    while "RUNNING" in st or "QUEUED" in st:
        if waited >= monitor_max_sec:
            tag = "HOLD_QUEUED" if "QUEUED" in st else "STILL_RUNNING"
            print(f"[{tag}] {active_ref}: {st} after {waited}s — call --resume_ref {active_ref}", flush=True)
            return 3
        interval = 20 if "QUEUED" in st else run_poll_sec
        time.sleep(interval)
        waited += interval
        poll_count += 1
        st, msg = _status_str(active_ref, owner, active_slug)
        print(f"  [monitor {waited:03d}s] {active_ref}: {st}", flush=True)
        if poll_count % 2 == 0 and "RUNNING" in st:
            _print_live_log_tail(active_ref, n_lines=6)
        if _is_quota_error(msg):
            print(f"[QUOTA_EXHAUSTED] during run: {msg}", flush=True)
            return QUOTA_EXIT_CODE

    print(f"[TERMINAL] {active_ref}: {st}", flush=True)
    _print_live_log_tail(active_ref, n_lines=10)
    pull_dir = repo_root / "kaggle_outputs" / active_slug
    pull_dir.mkdir(parents=True, exist_ok=True)
    rc_out, out_msg = _run_cli(
        ["uv", "run", "kaggle", "kernels", "output", active_ref, "-p", str(pull_dir)],
        timeout=300,
    )
    print(f"[output pull] rc={rc_out}: {out_msg[:260]}", flush=True)

    src_res = pull_dir / "results"
    search_root = src_res if src_res.exists() else pull_dir
    copied = 0
    for fpath in sorted(search_root.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.suffix in (".json", ".jsonl", ".log"):
            dest = out_dir / fpath.name
            dest.write_bytes(fpath.read_bytes())
            copied += 1
    print(f"[copied] {copied} result/pred/log files -> {out_dir}", flush=True)
    state_file = out_dir / "active_kernel.json"
    state_file.write_text(
        json.dumps({"ref": active_ref, "slug": active_slug, "status": st, "copied": copied}, indent=2),
        encoding="utf-8",
    )
    return 0 if "COMPLETE" in st and copied > 0 else 1


def _write_code_file(job_dir: Path, script_text: str, kernel_type: str) -> str:
    if kernel_type == "notebook":
        import nbformat as nbf
        nb = nbf.v4.new_notebook()
        nb.metadata = {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        }
        nb.cells = [nbf.v4.new_code_cell(script_text)]
        code_file = "run_kaggle.ipynb"
        nbf.write(nb, str(job_dir / code_file))
        return code_file
    code_file = "run_kaggle.py"
    (job_dir / code_file).write_text(script_text, encoding="utf-8")
    return code_file


def dispatch_and_monitor(
    jobs: list[dict[str, Any]],
    slug_base: str,
    out_dir: Path,
    accelerator: str = "auto",
    kernel_type: str = "script",
    queue_wait_sec: int = 50,
    post_delete_wait_sec: int = 30,
    poll_interval_sec: int = 5,
    run_poll_sec: int = 30,
    max_attempts: int = 4,
    attempt_offset: int = 0,
    monitor_max_sec: int = 420,
    timeout_sec: int | None = None,
    hold_queued: bool = False,
    owner: str = DEFAULT_OWNER,
) -> int:
    rem_gpu = _check_gpu_quota()
    if rem_gpu is not None:
        print(f"[quota] GPU remaining: {rem_gpu:.2f}h", flush=True)
        if rem_gpu <= 0.05:
            print("[QUOTA_EXHAUSTED] remaining GPU quota <= 0.05h", flush=True)
            return QUOTA_EXIT_CODE

    repo_root = Path.cwd()
    job_dir = repo_root / "kaggle_job"
    job_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_b64, raw_bytes = build_code_bundle_b64(repo_root)
    print(f"[bundle] packed {raw_bytes/1024:.1f} KB tar.gz ({len(bundle_b64)/1024:.1f} KB b64) type={kernel_type}", flush=True)

    script_text = _render_kaggle_script(bundle_b64, jobs, slug_base)
    code_file = _write_code_file(job_dir, script_text, kernel_type)

    base = _sanitize_slug(slug_base)
    acc_cycle: list[str | None] = (
        ["NvidiaTeslaT4", None] if accelerator == "auto" else [accelerator]
    )

    queued_ref: dict[str, str | None] = {"ref": None}

    def _cleanup_sig(signum: int, _frame: Any) -> None:
        ref = queued_ref["ref"]
        if ref:
            print(f"[signal {signum}] cleaning up queued kernel {ref}", flush=True)
            _delete_kernel(ref)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _cleanup_sig)
    signal.signal(signal.SIGINT, _cleanup_sig)

    active_ref: str | None = None
    active_slug: str | None = None
    active_acc: str | None = None
    terminal_early: str | None = None

    for local_idx in range(1, max_attempts + 1):
        attempt = attempt_offset + local_idx
        acc = acc_cycle[(attempt - 1) % len(acc_cycle)]
        acc_label = acc or "default-gpu"
        slug = f"{base}-r{attempt}"
        ref = f"{owner}/{slug}"
        meta: dict[str, Any] = {
            "id": ref,
            "title": slug,
            "code_file": code_file,
            "language": "python",
            "kernel_type": kernel_type,
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (job_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        push_cmd = ["uv", "run", "kaggle", "kernels", "push", "-p", str(job_dir)]
        if acc is not None:
            push_cmd += ["--accelerator", acc]
        if timeout_sec is not None:
            push_cmd += ["-t", str(timeout_sec)]

        rc, out = _run_cli(push_cmd, timeout=90)
        print(f"[attempt {attempt} ({local_idx}/{max_attempts})] push {ref} ({acc_label}/{kernel_type}) -> rc={rc}: {out[:200]}", flush=True)

        if rc != 0:
            if _is_quota_error(out):
                print(f"[QUOTA_EXHAUSTED] detected on push: {out}", flush=True)
                return QUOTA_EXIT_CODE
            if _is_rate_limit_error(out):
                print(f"[RATE_LIMITED_429] stopping immediately to respect Kaggle SaveKernel cooldown: {out[:240]}", flush=True)
                return RATE_LIMIT_EXIT_CODE
            time.sleep(15)
            continue

        queued_ref["ref"] = ref
        entered_running = False
        t_push = time.monotonic()
        while (time.monotonic() - t_push) < queue_wait_sec:
            remaining = queue_wait_sec - (time.monotonic() - t_push)
            time.sleep(max(0.5, min(poll_interval_sec, remaining)))
            elapsed = time.monotonic() - t_push
            st, msg = _status_str(ref, owner, slug)
            print(f"  [queue {elapsed:04.1f}/{queue_wait_sec}s] {ref} ({acc_label}): {st}", flush=True)
            if _is_quota_error(msg):
                print(f"[QUOTA_EXHAUSTED] detected in status: {msg}", flush=True)
                _delete_kernel(ref)
                queued_ref["ref"] = None
                return QUOTA_EXIT_CODE
            if "RUNNING" in st or "COMPLETE" in st:
                entered_running = True
                terminal_early = st
                break
            if "ERROR" in st or "CANCEL" in st:
                print(f"  [early terminal] {ref}: {st} | {msg[:240]}", flush=True)
                terminal_early = st
                break

        if entered_running:
            queued_ref["ref"] = None
            active_ref = ref
            active_slug = slug
            active_acc = acc_label
            break

        if hold_queued and "QUEUED" in st:
            queued_ref["ref"] = None
            state_file = out_dir / "active_kernel.json"
            state_file.write_text(
                json.dumps({"ref": ref, "slug": slug, "acc": acc_label, "kernel_type": kernel_type, "status": "QUEUED"}, indent=2),
                encoding="utf-8",
            )
            print(f"[HOLD_QUEUED] {ref} kept in queue — resume via --resume_ref {ref}", flush=True)
            return 3

        _delete_kernel(ref)
        queued_ref["ref"] = None
        if local_idx < max_attempts and post_delete_wait_sec > 0:
            print(f"  [pace] waiting {post_delete_wait_sec}s post-delete before next push...", flush=True)
            time.sleep(post_delete_wait_sec)

    if active_ref is None or active_slug is None:
        print(f"[NOT_ACQUIRED] No RUNNING GPU in batch (offset={attempt_offset}, attempts={max_attempts}).", flush=True)
        return 2

    state_file = out_dir / "active_kernel.json"
    state_file.write_text(
        json.dumps({"ref": active_ref, "slug": active_slug, "acc": active_acc, "kernel_type": kernel_type, "status": terminal_early}, indent=2),
        encoding="utf-8",
    )
    print(f"[ACQUIRED] {active_ref} on {active_acc} ({kernel_type}, status={terminal_early})", flush=True)
    return _monitor_and_pull(
        active_ref=active_ref,
        active_slug=active_slug,
        out_dir=out_dir,
        owner=owner,
        run_poll_sec=run_poll_sec,
        monitor_max_sec=monitor_max_sec,
        initial_status=terminal_early or "RUNNING",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs_json", type=str, default=None)
    parser.add_argument("--slug", type=str, default=None)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--accelerator", type=str, default="auto", choices=["auto", "NvidiaTeslaT4", "NvidiaL4"])
    parser.add_argument("--kernel_type", type=str, default="script", choices=["script", "notebook"])
    parser.add_argument("--queue_wait", type=int, default=50)
    parser.add_argument("--post_delete_wait", type=int, default=30)
    parser.add_argument("--max_attempts", type=int, default=4)
    parser.add_argument("--attempt_offset", type=int, default=0)
    parser.add_argument("--monitor_max_sec", type=int, default=420)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--hold_queued", action="store_true")
    parser.add_argument("--resume_ref", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_ref:
        owner, slug = args.resume_ref.split("/", 1)
        st, _ = _status_str(args.resume_ref, owner, slug)
        print(f"[RESUME] {args.resume_ref}: {st}", flush=True)
        rc = _monitor_and_pull(
            active_ref=args.resume_ref,
            active_slug=slug,
            out_dir=out_dir,
            owner=owner,
            monitor_max_sec=args.monitor_max_sec,
            initial_status=st or "RUNNING",
        )
        sys.exit(rc)

    if not args.jobs_json or not args.slug:
        parser.error("--jobs_json and --slug are required unless --resume_ref is set")

    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
    if args.dry_run:
        bundle_b64, raw_bytes = build_code_bundle_b64(Path.cwd())
        src = _render_kaggle_script(bundle_b64, jobs, args.slug)
        compile(src, "run_kaggle.py", "exec")
        print(f"DRY RUN OK: {len(jobs)} jobs, bundle={raw_bytes/1024:.1f} KB tar.gz ({len(bundle_b64)/1024:.1f} KB b64), script={len(src)/1024:.1f} KB")
        return

    rc = dispatch_and_monitor(
        jobs=jobs,
        slug_base=args.slug,
        out_dir=out_dir,
        accelerator=args.accelerator,
        kernel_type=args.kernel_type,
        queue_wait_sec=args.queue_wait,
        post_delete_wait_sec=args.post_delete_wait,
        poll_interval_sec=15 if args.hold_queued else 5,
        max_attempts=args.max_attempts,
        attempt_offset=args.attempt_offset,
        monitor_max_sec=args.monitor_max_sec,
        timeout_sec=args.timeout,
        hold_queued=args.hold_queued,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
