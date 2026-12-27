"""Zero-GPU tokenization & span-width diagnostics on mmBERT-base (TRAIN/DEV ONLY, NEVER TEST).

Measures:
1. Subword-per-word fertility ratio per language (PsiloQA) and per task (RAGTruth).
2. Gold span token-width percentiles (p50, p75, p90, p95, p99, max) & truncation rates at L_max=32/48/64.
3. Exact token positive rate & bounded-biaffine positive span-pair prior p_span -> optimal bias_init.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

from src.span_detection.data import SpanDetectionDataset, load_dataset_split


def _percentiles(vals: list[int]) -> dict[str, float]:
    if not vals:
        return {"count": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 2),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p75": round(float(np.percentile(arr, 75)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": int(arr.max()),
        "trunc_32": round(float((arr > 32).mean()), 4),
        "trunc_48": round(float((arr > 48).mean()), 4),
        "trunc_64": round(float((arr > 64).mean()), 4),
    }


def _safe_logit(p: float) -> float:
    p = max(1e-7, min(1.0 - 1e-7, float(p)))
    return round(math.log(p / (1.0 - p)), 3)


def analyze_dataset(
    dataset_name: str,
    tokenizer: Any,
    max_length: int = 1536,
    max_answer_len: int = 512,
    widths: tuple[int, ...] = (32, 48, 64),
) -> dict[str, Any]:
    # Strictly load ONLY train and dev pilot JSONL files — NEVER test!
    train_recs = load_dataset_split(dataset_name, "train", mode="pilot")
    dev_recs = load_dataset_split(dataset_name, "dev", mode="pilot")
    all_recs = train_recs + dev_recs

    ds = SpanDetectionDataset(all_recs, tokenizer, max_length=max_length, max_answer_len=max_answer_len, biaffine_max_width=max(widths))

    group_key = "lang" if dataset_name == "psiloqa" else "task_type"
    tok_pos = 0
    tok_tot = 0
    tok_pos_by_g: dict[str, int] = defaultdict(int)
    tok_tot_by_g: dict[str, int] = defaultdict(int)
    fertility_by_g: dict[str, list[float]] = defaultdict(list)
    multi_subword_word_frac_by_g: dict[str, list[float]] = defaultdict(list)

    all_widths: list[int] = []
    widths_by_g: dict[str, list[int]] = defaultdict(list)
    widths_by_type: dict[str, list[int]] = defaultdict(list)

    ans_truncated = 0
    ans_tot = len(ds)
    pos_spans_exact_by_w: dict[int, int] = {w: 0 for w in widths}
    total_valid_pairs_by_w: dict[int, int] = {w: 0 for w in widths}
    total_gold_spans_in_ans = 0
    aligned_zero_spans = 0

    for i in range(len(ds)):
        rec = all_recs[i]
        item = ds[i]
        g = str(rec.get(group_key, "unknown"))
        labels = item["tok_labels"]
        t_a = len(labels)
        if t_a == 0:
            continue
        wids = item["word_groups"]
        offsets = item["ans_offsets"]

        if rec["answer_len"] > 0 and offsets and offsets[-1][1] < rec["answer_len"] - 2:
            ans_truncated += 1

        # Token positive rate
        p_sum = sum(1 for x in labels if x > 0.5)
        tok_pos += p_sum
        tok_tot += t_a
        tok_pos_by_g[g] += p_sum
        tok_tot_by_g[g] += t_a

        # Subword-per-word fertility (only valid word_group_ids >= 0)
        valid_wids = [int(w) for w in wids if w >= 0]
        if valid_wids:
            counts: dict[int, int] = defaultdict(int)
            for w in valid_wids:
                counts[w] += 1
            fertility_by_g[g].append(len(valid_wids) / max(1, len(counts)))
            multi_subword_word_frac_by_g[g].append(
                sum(1 for c in counts.values() if c >= 2) / max(1, len(counts))
            )

        # Gold span token widths mapped through offsets
        gold_spans = rec["gold_spans"]
        gold_types = rec.get("gold_span_types", ["Unknown"] * len(gold_spans))
        for sp, stype in zip(gold_spans, gold_types):
            if len(sp) < 2:
                continue
            s_c, e_c = int(sp[0]), int(sp[1])
            if e_c <= s_c:
                continue
            total_gold_spans_in_ans += 1
            covered = [idx for idx, (os_, oe_) in enumerate(offsets) if oe_ > s_c and os_ < e_c]
            if not covered:
                aligned_zero_spans += 1
                continue
            w_tok = covered[-1] - covered[0] + 1
            all_widths.append(w_tok)
            widths_by_g[g].append(w_tok)
            st_low = str(stype).lower()
            if "conflict" in st_low:
                widths_by_type["Conflict"].append(w_tok)
            elif "baseless" in st_low:
                widths_by_type["Baseless"].append(w_tok)
            for w_cap in widths:
                if w_tok <= w_cap:
                    pos_spans_exact_by_w[w_cap] += 1

        # Exact number of valid bounded-width span pairs for sequence length t_a
        for w_cap in widths:
            eff_w = min(w_cap, t_a)
            # For k = 0..eff_w-1, valid starts = t_a - k
            pairs = sum(t_a - k for k in range(eff_w))
            total_valid_pairs_by_w[w_cap] += pairs

    p_tok = tok_pos / max(1, tok_tot)
    biaffine_priors = {}
    for w_cap in widths:
        p_sp = pos_spans_exact_by_w[w_cap] / max(1, total_valid_pairs_by_w[w_cap])
        biaffine_priors[f"L{w_cap}"] = {
            "pos_spans_captured": pos_spans_exact_by_w[w_cap],
            "total_gold_spans_mapped": len(all_widths),
            "recall_cap": round(pos_spans_exact_by_w[w_cap] / max(1, len(all_widths)), 4),
            "valid_pairs": total_valid_pairs_by_w[w_cap],
            "p_span_prior": round(p_sp, 7),
            "optimal_bias_init": _safe_logit(p_sp),
        }

    fertility_summary = {
        g: {
            "n_samples": len(fertility_by_g[g]),
            "subwords_per_word": round(float(np.mean(fertility_by_g[g])), 3),
            "multi_subword_word_frac": round(float(np.mean(multi_subword_word_frac_by_g[g])), 3),
            "tok_pos_rate": round(tok_pos_by_g[g] / max(1, tok_tot_by_g[g]), 4),
        }
        for g in sorted(fertility_by_g.keys())
    }

    return {
        "dataset": dataset_name,
        "splits_used": ["train_pilot", "dev_eval"],
        "n_samples": ans_tot,
        "ans_truncated_count": ans_truncated,
        "ans_truncated_rate": round(ans_truncated / max(1, ans_tot), 4),
        "total_gold_spans": total_gold_spans_in_ans,
        "aligned_zero_spans": aligned_zero_spans,
        "aligned_zero_rate": round(aligned_zero_spans / max(1, total_gold_spans_in_ans), 4),
        "tok_pos": tok_pos,
        "tok_total": tok_tot,
        "tok_pos_rate": round(p_tok, 5),
        "tok_optimal_bias_init": _safe_logit(p_tok),
        "span_width_overall": _percentiles(all_widths),
        "span_width_by_group": {g: _percentiles(widths_by_g[g]) for g in sorted(widths_by_g.keys())},
        "span_width_by_type": {t: _percentiles(widths_by_type[t]) for t in sorted(widths_by_type.keys())},
        "biaffine_priors": biaffine_priors,
        "fertility_by_group": fertility_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="jhu-clsp/mmBERT-base")
    parser.add_argument("--max_length", type=int, default=1536)
    parser.add_argument("--max_answer_len", type=int, default=512)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
    res = {
        "backbone": args.backbone,
        "max_length": args.max_length,
        "max_answer_len": args.max_answer_len,
        "psiloqa": analyze_dataset("psiloqa", tok, args.max_length, args.max_answer_len),
        "ragtruth": analyze_dataset("ragtruth", tok, args.max_length, args.max_answer_len),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved diagnostics to {out_p}")
    for ds_name in ("psiloqa", "ragtruth"):
        d = res[ds_name]
        print(
            f"[{ds_name}] n={d['n_samples']} tok_pos={d['tok_pos_rate']*100:.2f}% "
            f"zero_align={d['aligned_zero_rate']*100:.2f}% ans_trunc={d['ans_truncated_rate']*100:.2f}% "
            f"width_p50/p90/p95={d['span_width_overall'].get('p50')}/{d['span_width_overall'].get('p90')}/{d['span_width_overall'].get('p95')} "
            f"trunc@32/48/64={d['span_width_overall'].get('trunc_32',0)*100:.1f}%/{d['span_width_overall'].get('trunc_48',0)*100:.1f}%/{d['span_width_overall'].get('trunc_64',0)*100:.1f}% "
            f"bias@L32={d['biaffine_priors']['L32']['optimal_bias_init']} bias@L48={d['biaffine_priors']['L48']['optimal_bias_init']}"
        )


if __name__ == "__main__":
    main()
