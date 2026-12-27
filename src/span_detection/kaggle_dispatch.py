"""Self-extracting Kaggle GPU dispatcher with 50s queued-retry loop & quota watchdog.

Packages `src/span_detection/`, `experiments/configs/`, and `split_manifest.json` into a
single base64(tar.gz) payload inside `kaggle_job/run_kaggle.py`, pushes to Kaggle GPU
(NvidiaL4 preferred, NvidiaTeslaT4 fallback), retries QUEUED kernels after 50s wait by
deleting & re-pushing until RUNNING, monitors completion, and downloads ONLY JSON/JSONL
results (never checkpoints or HF cache).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any


QUOTA_EXIT_CODE = 42
DEFAULT_OWNER = "kingstar123"


def _sanitize_slug(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug[:44]


def build_code_bundle_b64(repo_root: Path) -> tuple[str, int]:
    """Pack src/span_detection/, experiments/configs/, and split_manifest.json into base64(tar.gz)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        # Ensure src/__init__.py exists in archive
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
    need_install = False
    try:
        import transformers
        from packaging import version
        v = version.parse(transformers.__version__)
        if not (version.parse("4.48.0") <= v < version.parse("5.0.0")):
            need_install = True
            log(f"transformers={{transformers.__version__}} outside [4.48, 5.0) -> reinstalling")
        else:
            log(f"transformers={{transformers.__version__}} OK")
    except Exception as exc:
        need_install = True
        log(f"transformers check failed ({{exc}}) -> installing")

    pkgs = []
    if need_install:
        pkgs.append("transformers>=4.48.0,<5.0.0")
    for mod, pkg in [
        ("yaml", "pyyaml"),
        ("datasets", "datasets>=3.0.0"),
        ("accelerate", "accelerate>=1.0.0"),
        ("safetensors", "safetensors"),
        ("sklearn", "scikit-learn"),
        ("scipy", "scipy"),
        ("pyarrow", "pyarrow"),
    ]:
        try:
            __import__(mod)
        except Exception:
            pkgs.append(pkg)

    if pkgs:
        log(f"Installing missing/pinned packages: {{pkgs}}")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *pkgs],
            check=True,
        )


def detect_gpu() -> dict:
    import torch
    n_gpu = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if n_gpu > 0 else "CPU"
    bf16_ok = bool(n_gpu > 0 and torch.cuda.is_bf16_supported())
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if n_gpu > 0 else 0.0
    disk = shutil.disk_usage("/tmp")
    info = {{
        "n_gpu": n_gpu,
        "gpu_name": name,
        "vram_gb": round(vram_gb, 2),
        "bf16_supported": bf16_ok,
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
        subprocess.run([sys.executable, "-m", "src.span_detection.download_and_audit"], cwd=str(WORK_DIR), env=env, check=True)
    ps_pilot = WORK_DIR / "data" / "eval" / "span_detection" / "psiloqa_train_pilot.jsonl"
    rt_pilot = WORK_DIR / "data" / "eval" / "span_detection" / "ragtruth_train_pilot.jsonl"
    if not (ps_pilot.exists() and rt_pilot.exists()):
        log("Preparing deterministic anti-leakage splits...")
        subprocess.run([sys.executable, "-m", "src.span_detection.data"], cwd=str(WORK_DIR), env=env, check=True)
    log("Data ready.")


def prefetch_backbone(backbone_name: str = "jhu-clsp/mmBERT-base") -> None:
    """Populate /tmp/hf_cache once before spawning parallel dual-T4 workers."""
    log(f"Prefetching tokenizer & model weights for {{backbone_name}}...")
    from transformers import AutoModel, AutoTokenizer
    AutoTokenizer.from_pretrained(backbone_name, use_fast=True)
    AutoModel.from_pretrained(backbone_name, attn_implementation="sdpa")
    log(f"Backbone {{backbone_name}} cached cleanly.")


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
    log(f"START [gpu={{gpu_id}}] {{tag}}: {{' '.join(cmd[2:])}}")
    log_file = RESULTS_DIR / f"{{tag}}.log"
    with log_file.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, cwd=str(WORK_DIR), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = round(time.time() - t0, 1)

    summary = {{
        "tag": tag,
        "dataset": job["dataset"],
        "mode": job.get("mode", "pilot"),
        "config": job["config"],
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
        except Exception as exc:
            summary["parse_err"] = str(exc)
    else:
        tail = log_file.read_text(encoding="utf-8", errors="ignore")[-1200:]
        log(f"FAIL {{tag}} (rc={{proc.returncode}}, {{dt}}s) tail:\\n{{tail}}")
    log(f"DONE  [gpu={{gpu_id}}] {{tag}} rc={{proc.returncode}} t={{dt}}s best={{summary.get('best_metric')}}% tok={{summary.get('tok_metric')}}% alpha={{summary.get('fuse_alpha')}}")
    return summary


def main() -> None:
    os.chdir(str(WORK_DIR))
    extract_bundle()
    ensure_packages()
    hw = detect_gpu()
    prepare_data()
    prefetch_backbone()

    is_t4 = "T4" in hw["gpu_name"].upper()
    default_bs = 4 if is_t4 else 8
    default_ga = 4 if is_t4 else 2
    # Use 2 parallel workers on dual-T4 when running multiple jobs
    max_workers = 2 if (is_t4 and hw["n_gpu"] >= 2 and len(JOBS) >= 2) else 1
    log(f"Dispatching {{len(JOBS)}} jobs with max_workers={{max_workers}} (default bs={{default_bs}}, ga={{default_ga}})")

    manifest_path = RESULTS_DIR / "run_manifest.json"
    completed = []

    if max_workers == 1:
        for job in JOBS:
            res = run_one_job(job, 0 if hw["n_gpu"] > 0 else None, default_bs, default_ga)
            completed.append(res)
            manifest_path.write_text(json.dumps({{"hardware": hw, "jobs": completed}}, indent=2), encoding="utf-8")
    else:
        import queue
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
            futs = [pool.submit(_worker, j) for j in JOBS]
            for fut in as_completed(futs):
                res = fut.result()
                completed.append(res)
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


def _fetch_raw_status(owner: str, slug: str) -> dict[str, Any]:
    """Query Kaggle REST API for detailed status + failureMessage if token is available."""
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
        "quota",
        "maximum weekly gpu",
        "gpu quota",
        "out of gpu",
        "exceeded your gpu",
        "weekly limit",
    )
    return any(k in low for k in keywords)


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
    while "RUNNING" in st or "QUEUED" in st:
        if waited >= monitor_max_sec:
            print(f"[STILL_RUNNING] {active_ref}: {st} after {waited}s — call --resume_ref {active_ref}", flush=True)
            return 3
        time.sleep(run_poll_sec)
        waited += run_poll_sec
        st, msg = _status_str(active_ref, owner, active_slug)
        print(f"  [monitor {waited:03d}s] {active_ref}: {st}", flush=True)
        if _is_quota_error(msg):
            print(f"[QUOTA_EXHAUSTED] during run: {msg}", flush=True)
            return QUOTA_EXIT_CODE

    print(f"[TERMINAL] {active_ref}: {st}", flush=True)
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
    if state_file.exists():
        state_file.write_text(
            json.dumps({"ref": active_ref, "slug": active_slug, "status": st, "copied": copied}, indent=2),
            encoding="utf-8",
        )
    return 0 if "COMPLETE" in st and copied > 0 else 1


def dispatch_and_monitor(
    jobs: list[dict[str, Any]],
    slug_base: str,
    out_dir: Path,
    accelerator: str = "auto",
    queue_wait_sec: int = 50,
    poll_interval_sec: int = 5,
    run_poll_sec: int = 30,
    max_attempts: int = 8,
    attempt_offset: int = 0,
    monitor_max_sec: int = 420,
    timeout_sec: int | None = None,
    owner: str = DEFAULT_OWNER,
) -> int:
    import signal

    repo_root = Path.cwd()
    job_dir = repo_root / "kaggle_job"
    job_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_b64, raw_bytes = build_code_bundle_b64(repo_root)
    print(f"[bundle] packed {raw_bytes/1024:.1f} KB tar.gz ({len(bundle_b64)/1024:.1f} KB b64)", flush=True)

    script_text = _render_kaggle_script(bundle_b64, jobs, slug_base)
    (job_dir / "run_kaggle.py").write_text(script_text, encoding="utf-8")

    base = _sanitize_slug(slug_base)
    # Standard Kaggle GPU accounts run NvidiaTeslaT4 (T4 x2); avoid wasting attempts on NvidiaL4
    acc_cycle = ["NvidiaTeslaT4"] if accelerator == "auto" else [accelerator]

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
        slug = f"{base}-r{attempt}"
        ref = f"{owner}/{slug}"
        meta = {
            "id": ref,
            "title": slug,
            "code_file": "run_kaggle.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (job_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        push_cmd = [
            "uv", "run", "kaggle", "kernels", "push",
            "-p", str(job_dir),
            "--accelerator", acc,
        ]
        if timeout_sec is not None:
            push_cmd += ["-t", str(timeout_sec)]
        rc, out = _run_cli(push_cmd, timeout=90)
        print(f"[attempt {attempt} ({local_idx}/{max_attempts})] push {ref} ({acc}) -> rc={rc}: {out[:200]}", flush=True)

        if rc != 0:
            if _is_quota_error(out):
                print(f"[QUOTA_EXHAUSTED] detected on push: {out}", flush=True)
                return QUOTA_EXIT_CODE
            time.sleep(8)
            continue

        queued_ref["ref"] = ref
        entered_running = False
        t_push = time.monotonic()
        while (time.monotonic() - t_push) < queue_wait_sec:
            remaining = queue_wait_sec - (time.monotonic() - t_push)
            time.sleep(max(0.5, min(poll_interval_sec, remaining)))
            elapsed = time.monotonic() - t_push
            st, msg = _status_str(ref, owner, slug)
            print(f"  [queue {elapsed:04.1f}/{queue_wait_sec}s] {ref} ({acc}): {st}", flush=True)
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
            active_acc = acc
            break

        _delete_kernel(ref)
        queued_ref["ref"] = None
        if local_idx < max_attempts:
            time.sleep(2)

    if active_ref is None or active_slug is None:
        print(f"[NOT_ACQUIRED] No RUNNING GPU in batch (offset={attempt_offset}, attempts={max_attempts}).", flush=True)
        return 2

    state_file = out_dir / "active_kernel.json"
    state_file.write_text(
        json.dumps({"ref": active_ref, "slug": active_slug, "acc": active_acc, "status": terminal_early}, indent=2),
        encoding="utf-8",
    )
    print(f"[ACQUIRED] {active_ref} on {active_acc} (status={terminal_early})", flush=True)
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
    parser.add_argument("--jobs_json", type=str, default=None, help="Path to JSON list of job dicts")
    parser.add_argument("--slug", type=str, default=None, help="Base Kaggle kernel slug")
    parser.add_argument("--out_dir", type=str, required=True, help="Local directory for JSON/JSONL outputs")
    parser.add_argument("--accelerator", type=str, default="auto", choices=["auto", "NvidiaL4", "NvidiaTeslaT4"])
    parser.add_argument("--queue_wait", type=int, default=50)
    parser.add_argument("--max_attempts", type=int, default=8)
    parser.add_argument("--attempt_offset", type=int, default=0)
    parser.add_argument("--monitor_max_sec", type=int, default=420)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--resume_ref", type=str, default=None, help="Resume monitoring/downloading an existing kernel ref")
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
        print(f"DRY RUN OK: {len(jobs)} jobs, bundle={raw_bytes/1024:.1f} KB tar.gz ({len(bundle_b64)/1024:.1f} KB b64)")
        return

    rc = dispatch_and_monitor(
        jobs=jobs,
        slug_base=args.slug,
        out_dir=out_dir,
        accelerator=args.accelerator,
        queue_wait_sec=args.queue_wait,
        max_attempts=args.max_attempts,
        attempt_offset=args.attempt_offset,
        monitor_max_sec=args.monitor_max_sec,
        timeout_sec=args.timeout,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
