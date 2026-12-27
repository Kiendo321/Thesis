"""Dual-slot Kaggle GPU acquisition: keep FIFO holder untouched while running gentle 50s lotto.

Slot #1 (`--hold_ref`): stays QUEUED uninterrupted to preserve FIFO seniority (0 SaveKernel calls).
Slot #2 (`--lotto_slug`): pushes at most 1 gently paced 50s attempt per window (alternating
script/notebook on NvidiaTeslaT4). Whichever slot enters RUNNING first wins and deletes the other.

Exit codes:
  10 = ACQUIRED (active_kernel.json written with winning ref)
  11 = HOLD_DEAD (hold_ref entered ERROR or CANCEL)
  14 = LOTTO_429 (rate limited on lotto; caller should pass --skip_lotto next 2 windows)
   3 = STILL_QUEUED (both waiting; call next window)
  42 = QUOTA_EXHAUSTED
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from src.span_detection.kaggle_dispatch import (
    DEFAULT_OWNER,
    QUOTA_EXIT_CODE,
    _check_gpu_quota,
    _delete_kernel,
    _is_quota_error,
    _is_rate_limit_error,
    _render_kaggle_script,
    _run_cli,
    _sanitize_slug,
    _status_str,
    _write_code_file,
    build_code_bundle_b64,
)


def _write_active(out_dir: Path, ref: str, source: str, status: str) -> None:
    slug = ref.split("/", 1)[1]
    (out_dir / "active_kernel.json").write_text(
        json.dumps({"ref": ref, "slug": slug, "source": source, "status": status}, indent=2),
        encoding="utf-8",
    )


def run_window(
    hold_ref: str,
    jobs_json: Path,
    lotto_slug_base: str,
    out_dir: Path,
    lotto_attempt: int,
    window_sec: int = 420,
    lotto_wait_sec: int = 50,
    skip_lotto: bool = False,
    owner: str = DEFAULT_OWNER,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    hold_owner, hold_slug = hold_ref.split("/", 1)
    t_win = time.monotonic()

    rem_gpu = _check_gpu_quota()
    if rem_gpu is not None and rem_gpu <= 0.05:
        print(f"[QUOTA_EXHAUSTED] remaining GPU quota: {rem_gpu:.2f}h", flush=True)
        return QUOTA_EXIT_CODE

    st_hold, msg_hold = _status_str(hold_ref, hold_owner, hold_slug)
    print(f"[dual-wait] hold={hold_ref} ({st_hold}) lotto_attempt={lotto_attempt} skip_lotto={skip_lotto} quota={rem_gpu}h", flush=True)
    if "RUNNING" in st_hold or "COMPLETE" in st_hold:
        _write_active(out_dir, hold_ref, "hold", st_hold)
        print(f"[ACQUIRED_HOLD] {hold_ref} is {st_hold}!", flush=True)
        return 10
    if "ERROR" in st_hold or "CANCEL" in st_hold:
        print(f"[HOLD_DEAD] {hold_ref} is {st_hold}: {msg_hold[:200]}", flush=True)
        return 11

    saw_429 = False
    if not skip_lotto:
        repo_root = Path.cwd()
        job_dir = repo_root / "kaggle_job"
        job_dir.mkdir(parents=True, exist_ok=True)
        jobs: list[dict[str, Any]] = json.loads(jobs_json.read_text(encoding="utf-8"))
        bundle_b64, _ = build_code_bundle_b64(repo_root)
        ktype = "script" if (lotto_attempt % 2 == 1) else "notebook"
        script_text = _render_kaggle_script(bundle_b64, jobs, lotto_slug_base)
        code_file = _write_code_file(job_dir, script_text, ktype)

        slug = f"{_sanitize_slug(lotto_slug_base)}-r{lotto_attempt}"
        lotto_ref = f"{owner}/{slug}"
        meta = {
            "id": lotto_ref,
            "title": slug,
            "code_file": code_file,
            "language": "python",
            "kernel_type": ktype,
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (job_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        rc, out = _run_cli(
            ["uv", "run", "kaggle", "kernels", "push", "-p", str(job_dir), "--accelerator", "NvidiaTeslaT4"],
            timeout=90,
        )
        print(f"  [lotto #{lotto_attempt}] push {lotto_ref} ({ktype}) -> rc={rc}: {out[:180]}", flush=True)
        if rc != 0:
            if _is_quota_error(out):
                print(f"[QUOTA_EXHAUSTED] {out}", flush=True)
                return QUOTA_EXIT_CODE
            if _is_rate_limit_error(out):
                print("[LOTTO_429] skipping lotto, holding FIFO slot only", flush=True)
                saw_429 = True
        else:
            t_lotto = time.monotonic()
            while (time.monotonic() - t_lotto) < lotto_wait_sec:
                time.sleep(5)
                st_l, msg_l = _status_str(lotto_ref, owner, slug)
                st_h, msg_h = _status_str(hold_ref, hold_owner, hold_slug)
                el = time.monotonic() - t_lotto
                print(f"    [lotto {el:04.1f}/{lotto_wait_sec}s] lotto={st_l} | hold={st_h}", flush=True)
                if _is_quota_error(msg_l) or _is_quota_error(msg_h):
                    _delete_kernel(lotto_ref)
                    return QUOTA_EXIT_CODE
                if "RUNNING" in st_l or "COMPLETE" in st_l:
                    print(f"[ACQUIRED_LOTTO] {lotto_ref} is {st_l}! Deleting hold {hold_ref}.", flush=True)
                    _delete_kernel(hold_ref)
                    _write_active(out_dir, lotto_ref, "lotto", st_l)
                    return 10
                if "RUNNING" in st_h or "COMPLETE" in st_h:
                    print(f"[ACQUIRED_HOLD] {hold_ref} is {st_h}! Deleting lotto {lotto_ref}.", flush=True)
                    _delete_kernel(lotto_ref)
                    _write_active(out_dir, hold_ref, "hold", st_h)
                    return 10
                if "ERROR" in st_l or "CANCEL" in st_l:
                    break
            _delete_kernel(lotto_ref)

    # Poll hold_ref read-only for remainder of window
    while (time.monotonic() - t_win) < window_sec:
        rem = window_sec - (time.monotonic() - t_win)
        time.sleep(max(1.0, min(20.0, rem)))
        st_h, msg_h = _status_str(hold_ref, hold_owner, hold_slug)
        el_w = time.monotonic() - t_win
        print(f"  [hold {el_w:05.1f}/{window_sec}s] {hold_ref}: {st_h}", flush=True)
        if _is_quota_error(msg_h):
            return QUOTA_EXIT_CODE
        if "RUNNING" in st_h or "COMPLETE" in st_h:
            _write_active(out_dir, hold_ref, "hold", st_h)
            print(f"[ACQUIRED_HOLD] {hold_ref} is {st_h}!", flush=True)
            return 10
        if "ERROR" in st_h or "CANCEL" in st_h:
            print(f"[HOLD_DEAD] {hold_ref} is {st_h}: {msg_h[:200]}", flush=True)
            return 11

    return 14 if saw_429 else 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hold_ref", type=str, required=True)
    parser.add_argument("--jobs_json", type=str, required=True)
    parser.add_argument("--lotto_slug", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--lotto_attempt", type=int, default=1)
    parser.add_argument("--window_sec", type=int, default=420)
    parser.add_argument("--lotto_wait_sec", type=int, default=50)
    parser.add_argument("--skip_lotto", action="store_true")
    args = parser.parse_args()

    rc = run_window(
        hold_ref=args.hold_ref,
        jobs_json=Path(args.jobs_json),
        lotto_slug_base=args.lotto_slug,
        out_dir=Path(args.out_dir),
        lotto_attempt=args.lotto_attempt,
        window_sec=args.window_sec,
        lotto_wait_sec=args.lotto_wait_sec,
        skip_lotto=args.skip_lotto,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
