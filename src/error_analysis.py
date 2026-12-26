"""Quantitative Error Analysis STRICTLY on dev_explore (anti-leakage enforced)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "data" / "eval"
RESULTS_DIR = ROOT / "experiments" / "results"
OUT_PATH = RESULTS_DIR / "error_analysis_dev_explore.json"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    assert "dev_confirm" not in path.name and "official_test" not in path.name, (
        f"ANTI-LEAKAGE VIOLATION: refused to read {path.name}"
    )
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def err_rate_by(rows: list[dict[str, Any]], key_fn) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[str(key_fn(r))].append(r)
    out = {}
    for k, items in sorted(buckets.items(), key=lambda x: -len(x[1])):
        n = len(items)
        errs = sum(1 for x in items if x["pred_label"] != x["gold_label"])
        fps = sum(1 for x in items if x["gold_label"] == 0 and x["pred_label"] == 1)
        fns = sum(1 for x in items if x["gold_label"] == 1 and x["pred_label"] == 0)
        pfail = sum(1 for x in items if x["pred_label"] not in (0, 1))
        out[k] = {
            "n": n,
            "errors": errs,
            "error_rate": round(errs / max(1, n), 4),
            "fp_missed_unfaithful": fps,
            "fn_over_strict": fns,
            "parse_fail": pfail,
        }
    return out


def length_bucket(val: int, cuts: tuple[int, int]) -> str:
    if val < cuts[0]:
        return f"short(<{cuts[0]})"
    if val < cuts[1]:
        return f"medium({cuts[0]}-{cuts[1]-1})"
    return f"long(>={cuts[1]})"


def analyze_dataset(dataset: str, exp_ids: dict[str, str]) -> dict[str, Any]:
    raw_recs = {r["id"]: r for r in load_jsonl(EVAL_DIR / f"{dataset}_dev_explore.jsonl")}
    preds_by_exp: dict[str, dict[str, dict[str, Any]]] = {}
    for name, eid in exp_ids.items():
        p = RESULTS_DIR / f"{eid}_{dataset}_dev_explore_preds.jsonl"
        preds_by_exp[name] = {r["id"]: r for r in load_jsonl(p)}

    # Use B3 (ag_cot) as primary detailed analysis + compare flips vs B1/B2
    primary_name = "B3_ag_cot"
    joined = []
    for rid, raw in raw_recs.items():
        p = preds_by_exp[primary_name][rid]
        ctx_len = len(" ".join(raw["context"]))
        claim_len = len(raw["claim"])
        joined.append(
            {
                **p,
                "ctx_chars": ctx_len,
                "claim_chars": claim_len,
                "num_passages": len(raw["context"]),
                "meta": raw.get("meta", {}),
                "context_snippet": " | ".join(c[:220] for c in raw["context"][:3]),
                "claim": raw["claim"],
                "query": raw.get("query", ""),
            }
        )

    # Flips between B1 -> B2 -> B3
    flips = {}
    pairs = [("B1_zeroshot", "B2_ag"), ("B2_ag", "B3_ag_cot"), ("B1_zeroshot", "B3_ag_cot")]
    for a, b in pairs:
        fixed, broke, both_wrong, both_right = 0, 0, 0, 0
        fp_to_tn, tn_to_fp, fn_to_tp, tp_to_fn = 0, 0, 0, 0
        for rid in raw_recs:
            ra = preds_by_exp[a][rid]
            rb = preds_by_exp[b][rid]
            ca = ra["pred_label"] == ra["gold_label"]
            cb = rb["pred_label"] == rb["gold_label"]
            if not ca and cb:
                fixed += 1
                if ra["gold_label"] == 0:
                    fp_to_tn += 1
                else:
                    fn_to_tp += 1
            elif ca and not cb:
                broke += 1
                if ra["gold_label"] == 0:
                    tn_to_fp += 1
                else:
                    tp_to_fn += 1
            elif not ca and not cb:
                both_wrong += 1
            else:
                both_right += 1
        flips[f"{a}_to_{b}"] = {
            "fixed": fixed,
            "broke": broke,
            "both_wrong": both_wrong,
            "both_right": both_right,
            "fp_to_tn_caught_hallu": fp_to_tn,
            "tn_to_fp_missed_hallu": tn_to_fp,
            "fn_to_tp_stopped_overstrict": fn_to_tp,
            "tp_to_fn_became_overstrict": tp_to_fn,
        }

    # Oracle union across B1, B2, B3 (headroom check)
    oracle_ok = sum(
        1
        for rid in raw_recs
        if any(preds_by_exp[name][rid]["pred_label"] == raw_recs[rid]["label"] for name in preds_by_exp)
    )
    all_wrong = sum(
        1
        for rid in raw_recs
        if all(preds_by_exp[name][rid]["pred_label"] != raw_recs[rid]["label"] for name in preds_by_exp)
    )

    ctx_vals = [x["ctx_chars"] for x in joined]
    claim_vals = [x["claim_chars"] for x in joined]
    ctx_cuts = (int(np.percentile(ctx_vals, 33)), int(np.percentile(ctx_vals, 67)))
    claim_cuts = (int(np.percentile(claim_vals, 33)), int(np.percentile(claim_vals, 67)))

    analysis: dict[str, Any] = {
        "dataset": dataset,
        "n": len(joined),
        "primary_baseline": primary_name,
        "flips": flips,
        "oracle_union_acc": round(oracle_ok / max(1, len(joined)), 4),
        "all_3_baselines_wrong": all_wrong,
        "by_lang": err_rate_by(joined, lambda x: x["lang"]),
        "by_ctx_len": err_rate_by(joined, lambda x: length_bucket(x["ctx_chars"], ctx_cuts)),
        "by_claim_len": err_rate_by(joined, lambda x: length_bucket(x["claim_chars"], claim_cuts)),
        "ctx_cuts_chars": list(ctx_cuts),
        "claim_cuts_chars": list(claim_cuts),
    }
    if dataset == "memerag":
        analysis["by_fine_grained_factuality"] = err_rate_by(
            joined, lambda x: x["meta"].get("fine_grained_factuality", "UNK")
        )
        analysis["by_relevance"] = err_rate_by(joined, lambda x: x["meta"].get("relevance", "UNK"))
        # Also break down B1, B2, B3 error rates by fine-grained factuality
        fg_compare = {}
        for bname in exp_ids:
            sub_rows = [
                {**preds_by_exp[bname][rid], "meta": raw_recs[rid].get("meta", {})} for rid in raw_recs
            ]
            fg_compare[bname] = err_rate_by(
                sub_rows, lambda x: x["meta"].get("fine_grained_factuality", "UNK")
            )
        analysis["by_fine_grained_compare_all_baselines"] = fg_compare
    else:
        analysis["by_generator_model"] = err_rate_by(joined, lambda x: x["meta"].get("model", "UNK"))

    # Per-baseline confusion summary
    analysis["confusion_all_baselines"] = {}
    for bname in exp_ids:
        rows = list(preds_by_exp[bname].values())
        tn = sum(1 for r in rows if r["gold_label"] == 0 and r["pred_label"] == 0)
        fp = sum(1 for r in rows if r["gold_label"] == 0 and r["pred_label"] == 1)
        fn = sum(1 for r in rows if r["gold_label"] == 1 and r["pred_label"] == 0)
        tp = sum(1 for r in rows if r["gold_label"] == 1 and r["pred_label"] == 1)
        analysis["confusion_all_baselines"][bname] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}

    # Select 6 concrete failure examples (3 FP, 3 FN across distinct languages)
    fps = [x for x in joined if x["gold_label"] == 0 and x["pred_label"] == 1]
    fns = [x for x in joined if x["gold_label"] == 1 and x["pred_label"] == 0]
    picked = []
    for pool, etype in [(fps, "FP_MISSED_UNFAITHFUL"), (fns, "FN_OVER_STRICT")]:
        used_langs = set()
        for ex in pool:
            if ex["lang"] in used_langs and len([p for p in picked if p["error_type"] == etype]) < 3:
                continue
            used_langs.add(ex["lang"])
            picked.append(
                {
                    "error_type": etype,
                    "id": ex["id"],
                    "lang": ex["lang"],
                    "gold_str": ex["gold_str"],
                    "pred_str": ex["pred_str"],
                    "query": ex["query"],
                    "claim": ex["claim"][:350],
                    "context_snippet": ex["context_snippet"][:500],
                    "fine_grained": ex["meta"].get("fine_grained_factuality", ""),
                    "human_comment": ex["meta"].get("comments", "")[:300],
                    "generator_model": ex["meta"].get("model", ""),
                    "b3_raw_output": ex["raw_output"][:500],
                }
            )
            if len([p for p in picked if p["error_type"] == etype]) >= 3:
                break
    analysis["failure_examples"] = picked
    return analysis


def main() -> None:
    exp_ids = {"B1_zeroshot": "EXP-001", "B2_ag": "EXP-002", "B3_ag_cot": "EXP-003"}
    out = {
        "split_analyzed": "dev_explore_ONLY",
        "memerag": analyze_dataset("memerag", exp_ids),
        "seahorse": analyze_dataset("seahorse", exp_ids),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved error analysis to {OUT_PATH.relative_to(ROOT)}")
    for ds in ("memerag", "seahorse"):
        d = out[ds]
        print(f"\n=== {ds.upper()} (dev_explore, n={d['n']}) ===")
        print(f"  confusion: {d['confusion_all_baselines']}")
        print(f"  oracle_union_acc={d['oracle_union_acc']} | all_3_wrong={d['all_3_baselines_wrong']}")
        print(f"  B2->B3 flips: {d['flips']['B2_ag_to_B3_ag_cot']}")
        print(f"  by_lang (B3): { {k: (v['error_rate'], v['fp_missed_unfaithful'], v['fn_over_strict']) for k, v in d['by_lang'].items()} }")
        if ds == "memerag":
            print(f"  by_fine_grained (B3): { {k: (v['n'], v['error_rate']) for k, v in d['by_fine_grained_factuality'].items()} }")
        else:
            print(f"  by_model (B3): { {k: (v['n'], v['error_rate'], v['fp_missed_unfaithful'], v['fn_over_strict']) for k, v in d['by_generator_model'].items()} }")


if __name__ == "__main__":
    main()
