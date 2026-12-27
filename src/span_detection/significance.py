"""Paired bootstrap significance testing on dev_preds JSONL for PsiloQA & RAGTruth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.span_detection.metrics import compute_sample_iou, spans_to_char_mask, tune_global_threshold
from src.span_detection.postprocess import load_dev_preds


def _align_records(
    recs_a: Sequence[dict[str, Any]],
    recs_b: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_id_a = {str(r["id"]): r for r in recs_a}
    by_id_b = {str(r["id"]): r for r in recs_b}
    common = sorted(set(by_id_a.keys()) & set(by_id_b.keys()))
    if not common:
        # Fall back to positional matching only when lengths match and IDs are absent
        if len(recs_a) == len(recs_b) and len(recs_a) > 0:
            return list(recs_a), list(recs_b)
        raise ValueError("No overlapping record IDs between prediction files")
    return [by_id_a[k] for k in common], [by_id_b[k] for k in common]


def paired_bootstrap_psiloqa(
    recs_base: Sequence[dict[str, Any]],
    recs_cand: Sequence[dict[str, Any]],
    thr_base: float | None = None,
    thr_cand: float | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap test on Macro-over-language Character-IoU (candidate - baseline)."""
    aligned_base, aligned_cand = _align_records(recs_base, recs_cand)
    tb = float(thr_base) if thr_base is not None else tune_global_threshold(aligned_base, "psiloqa")
    tc = float(thr_cand) if thr_cand is not None else tune_global_threshold(aligned_cand, "psiloqa")

    by_lang: dict[str, list[int]] = {}
    iou_base = np.zeros(len(aligned_base), dtype=np.float64)
    iou_cand = np.zeros(len(aligned_cand), dtype=np.float64)
    for i, (rb, rc) in enumerate(zip(aligned_base, aligned_cand)):
        ans_len = int(rb["answer_len"])
        gm = spans_to_char_mask(rb["gold_spans"], ans_len)
        iou_base[i] = compute_sample_iou(gm, np.asarray(rb["char_probs"]) >= tb)
        iou_cand[i] = compute_sample_iou(gm, np.asarray(rc["char_probs"]) >= tc)
        by_lang.setdefault(str(rb["lang"]), []).append(i)

    lang_indices = [np.array(idxs, dtype=np.int64) for idxs in by_lang.values()]
    obs_base = float(np.mean([iou_base[idxs].mean() for idxs in lang_indices]))
    obs_cand = float(np.mean([iou_cand[idxs].mean() for idxs in lang_indices]))
    obs_delta = obs_cand - obs_base

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        lang_deltas = []
        for idxs in lang_indices:
            sample = rng.choice(idxs, size=len(idxs), replace=True)
            lang_deltas.append(iou_cand[sample].mean() - iou_base[sample].mean())
        deltas[b] = float(np.mean(lang_deltas))

    ci_lo, ci_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    # One-sided p-value for H1: candidate > baseline
    p_one_sided = float((np.sum(deltas <= 0.0) + 1) / (n_boot + 1))
    p_two_sided = float(min(1.0, 2.0 * min((np.sum(deltas <= 0.0) + 1) / (n_boot + 1), (np.sum(deltas >= 0.0) + 1) / (n_boot + 1))))
    return {
        "metric": "macro_lang_char_iou",
        "n_samples": len(aligned_base),
        "n_languages": len(lang_indices),
        "n_boot": n_boot,
        "seed": seed,
        "thr_base": tb,
        "thr_cand": tc,
        "score_base": round(obs_base, 6),
        "score_cand": round(obs_cand, 6),
        "delta": round(obs_delta, 6),
        "ci_95": [round(ci_lo, 6), round(ci_hi, 6)],
        "p_one_sided": round(p_one_sided, 6),
        "p_two_sided": round(p_two_sided, 6),
        "significant_005": bool(p_two_sided < 0.05),
    }


def paired_bootstrap_ragtruth(
    recs_base: Sequence[dict[str, Any]],
    recs_cand: Sequence[dict[str, Any]],
    thr_base: float | None = None,
    thr_cand: float | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap test on Micro Character Span-F1 (candidate - baseline)."""
    aligned_base, aligned_cand = _align_records(recs_base, recs_cand)
    tb = float(thr_base) if thr_base is not None else tune_global_threshold(aligned_base, "ragtruth")
    tc = float(thr_cand) if thr_cand is not None else tune_global_threshold(aligned_cand, "ragtruth")

    n = len(aligned_base)
    tp_b = np.zeros(n, dtype=np.float64)
    fp_b = np.zeros(n, dtype=np.float64)
    fn_b = np.zeros(n, dtype=np.float64)
    tp_c = np.zeros(n, dtype=np.float64)
    fp_c = np.zeros(n, dtype=np.float64)
    fn_c = np.zeros(n, dtype=np.float64)

    for i, (rb, rc) in enumerate(zip(aligned_base, aligned_cand)):
        ans_len = int(rb["answer_len"])
        gm = spans_to_char_mask(rb["gold_spans"], ans_len)
        pb = np.asarray(rb["char_probs"]) >= tb
        pc = np.asarray(rc["char_probs"]) >= tc
        tp_b[i] = float(np.logical_and(gm, pb).sum())
        fp_b[i] = float(np.logical_and(~gm, pb).sum())
        fn_b[i] = float(np.logical_and(gm, ~pb).sum())
        tp_c[i] = float(np.logical_and(gm, pc).sum())
        fp_c[i] = float(np.logical_and(~gm, pc).sum())
        fn_c[i] = float(np.logical_and(gm, ~pc).sum())

    def _f1(tp: float, fp: float, fn: float) -> float:
        denom = 2.0 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0

    obs_base = _f1(tp_b.sum(), fp_b.sum(), fn_b.sum())
    obs_cand = _f1(tp_c.sum(), fp_c.sum(), fn_c.sum())
    obs_delta = obs_cand - obs_base

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idxs = rng.integers(0, n, size=n)
        fb = _f1(tp_b[idxs].sum(), fp_b[idxs].sum(), fn_b[idxs].sum())
        fc = _f1(tp_c[idxs].sum(), fp_c[idxs].sum(), fn_c[idxs].sum())
        deltas[b] = fc - fb

    ci_lo, ci_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_one_sided = float((np.sum(deltas <= 0.0) + 1) / (n_boot + 1))
    p_two_sided = float(min(1.0, 2.0 * min((np.sum(deltas <= 0.0) + 1) / (n_boot + 1), (np.sum(deltas >= 0.0) + 1) / (n_boot + 1))))
    return {
        "metric": "micro_char_span_f1",
        "n_samples": n,
        "n_boot": n_boot,
        "seed": seed,
        "thr_base": tb,
        "thr_cand": tc,
        "score_base": round(obs_base, 6),
        "score_cand": round(obs_cand, 6),
        "delta": round(obs_delta, 6),
        "ci_95": [round(ci_lo, 6), round(ci_hi, 6)],
        "p_one_sided": round(p_one_sided, 6),
        "p_two_sided": round(p_two_sided, 6),
        "significant_005": bool(p_two_sided < 0.05),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["psiloqa", "ragtruth"], required=True)
    parser.add_argument("--base", type=str, required=True)
    parser.add_argument("--cand", type=str, required=True)
    parser.add_argument("--base_key", type=str, default="fused_tok_probs")
    parser.add_argument("--cand_key", type=str, default="fused_tok_probs")
    parser.add_argument("--thr_base", type=float, default=None)
    parser.add_argument("--thr_cand", type=float, default=None)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    rb = load_dev_preds(args.base, prob_key=args.base_key)
    rc = load_dev_preds(args.cand, prob_key=args.cand_key)
    if args.dataset == "psiloqa":
        res = paired_bootstrap_psiloqa(rb, rc, args.thr_base, args.thr_cand, args.n_boot, args.seed)
    else:
        res = paired_bootstrap_ragtruth(rb, rc, args.thr_base, args.thr_cand, args.n_boot, args.seed)

    res["base_file"] = args.base
    res["cand_file"] = args.cand
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
