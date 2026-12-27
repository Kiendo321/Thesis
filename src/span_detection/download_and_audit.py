"""Download raw immutable snapshots of s-nlp/PsiloQA & wandb/RAGTruth-processed and verify schemas."""

from __future__ import annotations

import json
from pathlib import Path
from datasets import load_dataset


def main() -> None:
    raw_dir = Path("data/raw")
    (raw_dir / "psiloqa").mkdir(parents=True, exist_ok=True)
    (raw_dir / "ragtruth").mkdir(parents=True, exist_ok=True)

    print("=== Downloading s-nlp/PsiloQA ===")
    ps = load_dataset("s-nlp/PsiloQA")
    print(ps)
    for sp in ps.keys():
        out = raw_dir / "psiloqa" / f"{sp}.parquet"
        ps[sp].to_parquet(str(out))
        print(f"Saved {out} ({len(ps[sp])} rows, {out.stat().st_size / 1e6:.2f} MB)")

    print("PsiloQA columns:", list(ps["validation"].column_names))
    non_empty = [r for r in ps["validation"] if r.get("labels") and len(r["labels"]) > 0][:3]
    for i, r in enumerate(non_empty):
        ans = str(r.get("llm_answer", ""))
        lbls = r.get("labels")
        print(f"  PS[{i}] lang={r.get('lang')} ans_len={len(ans)} labels={lbls}")
        print(f"    annotated_span={str(r.get('annotated_span', ''))[:200]}")
        print(f"    llm_answer={ans[:200]}")
        if isinstance(lbls, list):
            for sp_pair in lbls[:3]:
                if isinstance(sp_pair, (list, tuple)) and len(sp_pair) == 2:
                    s, e = int(sp_pair[0]), int(sp_pair[1])
                    print(f"    slice[{s}:{e}] = {repr(ans[s:e])}")

    print("\n=== Downloading wandb/RAGTruth-processed ===")
    rt = load_dataset("wandb/RAGTruth-processed")
    print(rt)
    for sp in rt.keys():
        out = raw_dir / "ragtruth" / f"{sp}.parquet"
        rt[sp].to_parquet(str(out))
        print(f"Saved {out} ({len(rt[sp])} rows, {out.stat().st_size / 1e6:.2f} MB)")

    print("RAGTruth columns:", list(rt["train"].column_names))
    rt_non_empty = [
        r for r in rt["train"]
        if r.get("hallucination_labels") and str(r["hallucination_labels"]).strip() not in ("", "[]")
    ][:3]
    for i, r in enumerate(rt_non_empty):
        hl_raw = r["hallucination_labels"]
        ans = str(r.get("output", ""))
        print(f"  RT[{i}] task={r.get('task_type')} ctx_len={len(str(r.get('context', '')))} out_len={len(ans)}")
        print(f"    raw_type={type(hl_raw).__name__} raw={str(hl_raw)[:400]}")
        parsed = json.loads(hl_raw) if isinstance(hl_raw, str) else hl_raw
        if isinstance(parsed, list) and parsed:
            item = parsed[0]
            print(f"    first_item_keys={list(item.keys())}")
            s, e = int(item["start"]), int(item["end"])
            print(f"    slice[{s}:{e}] = {repr(ans[s:e])} | text={repr(item.get('text', '')[:120])}")


if __name__ == "__main__":
    main()
