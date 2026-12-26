"""Quantitative EDA on processed pools (excluding frozen test) and dev_explore split.

CRITICAL ANTI-LEAKAGE: Never prints or inspects individual rows of dev_confirm or official_test.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "data" / "eval"
OUT_PATH = ROOT / "experiments" / "results" / "eda_summary.json"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def quantiles(vals: list[int]) -> dict[str, float]:
    if not vals:
        return {}
    arr = np.asarray(vals, dtype=float)
    return {
        "min": float(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
        "mean": round(float(arr.mean()), 1),
    }


def analyze_records(records: list[dict[str, Any]], include_meta_breakdown: bool = True) -> dict[str, Any]:
    lang_counts = Counter(r["lang"] for r in records)
    label_counts = Counter(r["label_str"] for r in records)
    by_lang_label: dict[str, Counter] = defaultdict(Counter)
    ctx_chars, claim_chars, ctx_words, claim_words, n_passages = [], [], [], [], []
    seen_texts = set()
    exact_dups = 0
    fine_grained = Counter()
    relevance = Counter()
    gen_models = Counter()

    for r in records:
        by_lang_label[r["lang"]][r["label_str"]] += 1
        ctx_str = " ".join(r["context"])
        ctx_chars.append(len(ctx_str))
        claim_chars.append(len(r["claim"]))
        ctx_words.append(len(ctx_str.split()))
        claim_words.append(len(r["claim"].split()))
        n_passages.append(len(r["context"]))
        sig = (r["lang"], ctx_str[:200], r["claim"])
        if sig in seen_texts:
            exact_dups += 1
        else:
            seen_texts.add(sig)
        if include_meta_breakdown:
            meta = r.get("meta", {})
            if "fine_grained_factuality" in meta and meta["fine_grained_factuality"]:
                fine_grained[meta["fine_grained_factuality"]] += 1
            if "relevance" in meta and meta["relevance"]:
                relevance[meta["relevance"]] += 1
            if "model" in meta and meta["model"]:
                gen_models[meta["model"]] += 1

    out: dict[str, Any] = {
        "n_records": len(records),
        "n_unique_groups": len({r["group_id"] for r in records}),
        "languages": dict(sorted(lang_counts.items())),
        "labels": dict(sorted(label_counts.items())),
        "pos_rate": round(label_counts["Supported"] / max(1, len(records)), 4),
        "by_lang_label": {k: dict(sorted(v.items())) for k, v in sorted(by_lang_label.items())},
        "context_chars": quantiles(ctx_chars),
        "context_words": quantiles(ctx_words),
        "claim_chars": quantiles(claim_chars),
        "claim_words": quantiles(claim_words),
        "num_passages": quantiles(n_passages),
        "exact_dup_signatures": exact_dups,
    }
    if include_meta_breakdown:
        if fine_grained:
            out["fine_grained_factuality"] = dict(fine_grained.most_common())
        if relevance:
            out["relevance"] = dict(relevance.most_common())
        if gen_models:
            out["generator_models"] = dict(gen_models.most_common())
    return out


def main() -> None:
    manifest = json.loads((EVAL_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    frozen_mem_gids = set(manifest["frozen_official_test_info"]["memerag_frozen_group_ids"])

    # Filter out frozen official_test from MEMERAG pool before EDA
    mem_pool = [r for r in load_jsonl(PROC_DIR / "memerag_all.jsonl") if r["group_id"] not in frozen_mem_gids]
    sea_pool = load_jsonl(PROC_DIR / "seahorse_val_all.jsonl")

    mem_exp = load_jsonl(EVAL_DIR / "memerag_dev_explore.jsonl")
    sea_exp = load_jsonl(EVAL_DIR / "seahorse_dev_explore.jsonl")

    summary = {
        "preprocessing_stats": manifest["preprocessing_stats"],
        "pools_excluding_frozen_test": {
            "memerag_dev_pool": analyze_records(mem_pool, include_meta_breakdown=False),
            "seahorse_val_pool": analyze_records(sea_pool, include_meta_breakdown=True),
        },
        "dev_explore_detailed": {
            "memerag_dev_explore": analyze_records(mem_exp, include_meta_breakdown=True),
            "seahorse_dev_explore": analyze_records(sea_exp, include_meta_breakdown=True),
        },
        "eval_split_counts": {
            name: {k: v for k, v in info.items() if k != "sha256"}
            for name, info in manifest["splits"].items()
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== EDA SUMMARY ===")
    for k, v in summary["pools_excluding_frozen_test"].items():
        print(f"  {k}: n={v['n_records']}, groups={v['n_unique_groups']}, pos_rate={v['pos_rate']}, ctx_p50={v['context_chars']['p50']:.0f}ch, claim_p50={v['claim_chars']['p50']:.0f}ch, dups={v['exact_dup_signatures']}")
    for k, v in summary["dev_explore_detailed"].items():
        print(f"  {k}: n={v['n_records']}, groups={v['n_unique_groups']}, pos_rate={v['pos_rate']}, langs={v['languages']}")
        if "fine_grained_factuality" in v:
            print(f"    fine_grained: {v['fine_grained_factuality']}")
        if "generator_models" in v:
            print(f"    models: {v['generator_models']}")
    print(f"  Saved: {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
