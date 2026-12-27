"""Read-only monitor for 1-2 concurrent Kaggle GPU FIFO kernels (zero SaveKernel calls).

Polls each kernel via fast HTTPS GET every 30s, streams live `-f` log tail every 60s when
RUNNING, and immediately downloads JSON/JSONL/log outputs when any kernel reaches a
terminal state (COMPLETE / ERROR / CANCEL).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.span_detection.kaggle_dispatch import (
    QUOTA_EXIT_CODE,
    _is_quota_error,
    _monitor_and_pull,
    _print_live_log_tail,
    _status_str,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs="+", required=True, help="Pairs of owner/slug:out_dir")
    parser.add_argument("--monitor_max_sec", type=int, default=420)
    parser.add_argument("--poll_sec", type=int, default=30)
    args = parser.parse_args()

    targets: list[tuple[str, str, str, Path]] = []
    for item in args.targets:
        ref, out_s = item.split(":", 1)
        owner, slug = ref.split("/", 1)
        od = Path(out_s)
        od.mkdir(parents=True, exist_ok=True)
        targets.append((ref, owner, slug, od))

    waited = 0
    poll_n = 0
    while True:
        poll_n += 1
        active_count = 0
        for ref, owner, slug, od in targets:
            st, msg = _status_str(ref, owner, slug)
            print(f"  [multi {waited:03d}s] {ref}: {st}", flush=True)
            if _is_quota_error(msg):
                print(f"[QUOTA_EXHAUSTED] {ref}: {msg}", flush=True)
                sys.exit(QUOTA_EXIT_CODE)
            if "RUNNING" in st or "QUEUED" in st:
                active_count += 1
                if "RUNNING" in st and poll_n % 2 == 0:
                    _print_live_log_tail(ref, n_lines=6)
            else:
                # Immediately pull outputs for any terminal kernel
                print(f"[TERMINAL_DETECTED] {ref}: {st} -> pulling outputs to {od}", flush=True)
                rc = _monitor_and_pull(
                    active_ref=ref,
                    active_slug=slug,
                    out_dir=od,
                    owner=owner,
                    monitor_max_sec=0,
                    initial_status=st,
                )
                print(f"[DONE_TARGET] {ref} status={st} pull_rc={rc}", flush=True)
                sys.exit(0 if "COMPLETE" in st and rc == 0 else 1)

        if active_count == 0 or waited >= args.monitor_max_sec:
            print(f"[STILL_ACTIVE] after {waited}s ({active_count} active targets)", flush=True)
            sys.exit(3)
        time.sleep(args.poll_sec)
        waited += args.poll_sec


if __name__ == "__main__":
    main()
