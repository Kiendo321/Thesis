"""Deterministic zero-GPU post-processing & CV threshold calibration on dev_preds JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.model_selection import KFold

from src.span_detection.metrics import (
    compute_psiloqa_metrics,
    compute_ragtruth_metrics,
    project_token_probs_to_char_probs,
    spans_to_char_mask,
    tune_global_threshold,
)


def load_dev_preds(path: str | Path, prob_key: str = "fused_tok_probs") -> list[dict[str, Any]]:
    """Load compact dev_preds JSONL and reconstruct character-level probabilities."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            tok_probs = item.get(prob_key)
            if tok_probs is None:
                tok_probs = item.get("tok_probs", [])
            offsets = [tuple(p) for p in item.get("offsets", [])]
            ans_len = int(item["answer_len"])
            char_probs = project_token_probs_to_char_probs(tok_probs, offsets, ans_len)
            rows.append(
                {
                    "id": item.get("id", ""),
                    "lang": item.get("lang", "en"),
                    "task_type": item.get("task_type", "Unknown"),
                    "answer_len": ans_len,
                    "context_len": int(item.get("context_len", 0)),
                    "answer_text": item.get("answer_text", ""),
                    "gold_spans": item.get("gold_spans", []),
                    "gold_span_types": item.get("gold_span_types", []),
                    "char_probs": char_probs,
                    "resp_prob": item.get("resp_prob"),
                }
            )
    return rows


def bridge_single_space_gaps(
    char_probs: np.ndarray,
    answer_text: str,
    threshold: float,
    max_gap: int = 1,
) -> np.ndarray:
    """Boost whitespace/punctuation gaps of length <= max_gap strictly between predicted chars.

    Returns a copy of `char_probs` where interior single-space gaps between two positive
    characters (>= threshold) are raised to `threshold` to reduce subword/space fragmentation.
    """
    out = np.asarray(char_probs, dtype=np.float32).copy()
    n = len(out)
    if n == 0 or max_gap <= 0:
        return out
    mask = out >= threshold
    i = 0
    while i < n:
        if mask[i]:
            j = i + 1
            while j < n and not mask[j]:
                j += 1
            gap = j - (i + 1)
            if j < n and 1 <= gap <= max_gap:
                gap_str = answer_text[i + 1 : j] if len(answer_text) >= j else " " * gap
                if gap_str.strip() == "" or all(ch in " -/,." for ch in gap_str):
                    out[i + 1 : j] = np.maximum(out[i + 1 : j], float(threshold))
            i = j
        else:
            i += 1
    return out


def apply_gap_bridging(
    records: Sequence[dict[str, Any]],
    threshold: float,
    max_gap: int = 1,
) -> list[dict[str, Any]]:
    bridged: list[dict[str, Any]] = []
    for rec in records:
        cp = bridge_single_space_gaps(
            np.asarray(rec["char_probs"], dtype=np.float32),
            rec.get("answer_text", ""),
            threshold=threshold,
            max_gap=max_gap,
        )
        bridged.append({**rec, "char_probs": cp})
    return bridged


def kfold_cv_calibrate_psiloqa(
    records: Sequence[dict[str, Any]],
    n_splits: int = 5,
    seed: int = 42,
    grid: Sequence[float] | None = None,
    bridge_gap: int = 0,
) -> dict[str, Any]:
    """Out-of-fold calibration for global vs per-language thresholds on PsiloQA."""
    candidates = list(grid) if grid is not None else [round(x, 2) for x in np.linspace(0.15, 0.85, 15)]
    n = len(records)
    if n < n_splits:
        raise ValueError(f"Need at least {n_splits} records for {n_splits}-fold CV, got {n}")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_global_records: list[dict[str, Any]] = []
    oof_lang_records: list[dict[str, Any]] = []
    fold_global_thrs: list[float] = []
    fold_lang_thrs: list[dict[str, float]] = []

    for tr_idx, va_idx in kf.split(np.arange(n)):
        tr_recs = [records[i] for i in tr_idx]
        va_recs = [records[i] for i in va_idx]

        g_thr = tune_global_threshold(tr_recs, "psiloqa", grid=candidates)
        fold_global_thrs.append(g_thr)

        # Per-language threshold tuned strictly on fold train
        langs = sorted({str(r["lang"]) for r in tr_recs})
        lang_thrs: dict[str, float] = {}
        for lang in langs:
            sub = [r for r in tr_recs if str(r["lang"]) == lang]
            if len(sub) >= 15:
                lang_thrs[lang] = tune_global_threshold(sub, "psiloqa", grid=candidates)
            else:
                lang_thrs[lang] = g_thr
        fold_lang_thrs.append(lang_thrs)

        for rec in va_recs:
            cp = np.asarray(rec["char_probs"], dtype=np.float32)
            if bridge_gap > 0:
                cp_g = bridge_single_space_gaps(cp, rec.get("answer_text", ""), g_thr, bridge_gap)
                lt = lang_thrs.get(str(rec["lang"]), g_thr)
                cp_l = bridge_single_space_gaps(cp, rec.get("answer_text", ""), lt, bridge_gap)
            else:
                cp_g = cp
                cp_l = cp
                lt = lang_thrs.get(str(rec["lang"]), g_thr)
            oof_global_records.append({**rec, "char_probs": (cp_g >= g_thr).astype(np.float32)})
            oof_lang_records.append({**rec, "char_probs": (cp_l >= lt).astype(np.float32)})

    return {
        "n_splits": n_splits,
        "bridge_gap": bridge_gap,
        "global_cv": compute_psiloqa_metrics(oof_global_records, threshold=0.5),
        "per_lang_cv": compute_psiloqa_metrics(oof_lang_records, threshold=0.5),
        "median_global_thr": float(np.median(fold_global_thrs)),
        "fold_global_thrs": fold_global_thrs,
    }


def kfold_cv_calibrate_ragtruth(
    records: Sequence[dict[str, Any]],
    n_splits: int = 5,
    seed: int = 42,
    grid: Sequence[float] | None = None,
    gate_grid: Sequence[float] | None = None,
    bridge_gap: int = 0,
) -> dict[str, Any]:
    """Out-of-fold calibration for global, per-task, and Response Gate thresholds on RAGTruth."""
    candidates = list(grid) if grid is not None else [round(x, 2) for x in np.linspace(0.15, 0.85, 15)]
    has_resp = any(r.get("resp_prob") is not None for r in records)
    g_cands = list(gate_grid) if gate_grid is not None else [0.3, 0.4, 0.5, 0.6, 0.7]
    n = len(records)
    if n < n_splits:
        raise ValueError(f"Need at least {n_splits} records for {n_splits}-fold CV, got {n}")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_global: list[dict[str, Any]] = []
    oof_task: list[dict[str, Any]] = []
    oof_gate: list[dict[str, Any]] = []
    fold_global_thrs: list[float] = []
    fold_gate_thrs: list[float] = []

    for tr_idx, va_idx in kf.split(np.arange(n)):
        tr_recs = [records[i] for i in tr_idx]
        va_recs = [records[i] for i in va_idx]

        g_thr = tune_global_threshold(tr_recs, "ragtruth", grid=candidates)
        fold_global_thrs.append(g_thr)

        tasks = sorted({str(r["task_type"]) for r in tr_recs})
        task_thrs: dict[str, float] = {}
        for t in tasks:
            sub = [r for r in tr_recs if str(r["task_type"]) == t]
            task_thrs[t] = tune_global_threshold(sub, "ragtruth", grid=candidates) if len(sub) >= 20 else g_thr

        best_r_thr = None
        if has_resp:
            best_f1 = -1.0
            for rt in g_cands:
                sc = compute_ragtruth_metrics(tr_recs, threshold=g_thr, resp_threshold=rt)["span_f1"]
                if sc > best_f1:
                    best_f1 = sc
                    best_r_thr = rt
            fold_gate_thrs.append(float(best_r_thr))

        for rec in va_recs:
            cp = np.asarray(rec["char_probs"], dtype=np.float32)
            cp_g = bridge_single_space_gaps(cp, rec.get("answer_text", ""), g_thr, bridge_gap) if bridge_gap > 0 else cp
            pred_g = (cp_g >= g_thr).astype(np.float32)
            oof_global.append({**rec, "char_probs": pred_g})

            tt = task_thrs.get(str(rec["task_type"]), g_thr)
            cp_t = bridge_single_space_gaps(cp, rec.get("answer_text", ""), tt, bridge_gap) if bridge_gap > 0 else cp
            pred_t = (cp_t >= tt).astype(np.float32)
            oof_task.append({**rec, "char_probs": pred_t})

            if has_resp and best_r_thr is not None:
                rp = rec.get("resp_prob")
                pred_gate = pred_g if (rp is None or float(rp) >= best_r_thr) else np.zeros_like(pred_g)
                oof_gate.append({**rec, "char_probs": pred_gate})

    out: dict[str, Any] = {
        "n_splits": n_splits,
        "bridge_gap": bridge_gap,
        "global_cv": compute_ragtruth_metrics(oof_global, threshold=0.5),
        "per_task_cv": compute_ragtruth_metrics(oof_task, threshold=0.5),
        "median_global_thr": float(np.median(fold_global_thrs)),
        "fold_global_thrs": fold_global_thrs,
    }
    if has_resp:
        out["global_plus_gate_cv"] = compute_ragtruth_metrics(oof_gate, threshold=0.5)
        out["median_gate_thr"] = float(np.median(fold_gate_thrs))
        out["fold_gate_thrs"] = fold_gate_thrs
    return out


def compute_sample_counts_for_check(records: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Quick helper to verify loaded record counts match gold mask shapes."""
    pos_samples = sum(
        1 for r in records if spans_to_char_mask(r["gold_spans"], int(r["answer_len"])).any()
    )
    return {"total": len(records), "positive_samples": pos_samples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["psiloqa", "ragtruth"], required=True)
    parser.add_argument("--preds", type=str, required=True)
    parser.add_argument("--prob_key", type=str, default="fused_tok_probs")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--bridge_gap", type=int, default=1)
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    records = load_dev_preds(args.preds, prob_key=args.prob_key)
    if args.dataset == "psiloqa":
        raw_cv = kfold_cv_calibrate_psiloqa(records, n_splits=args.n_splits, bridge_gap=0)
        br_cv = kfold_cv_calibrate_psiloqa(records, n_splits=args.n_splits, bridge_gap=args.bridge_gap)
        res = {"dataset": "psiloqa", "preds": args.preds, "prob_key": args.prob_key, "no_bridge": raw_cv, "with_bridge": br_cv}
    else:
        raw_cv = kfold_cv_calibrate_ragtruth(records, n_splits=args.n_splits, bridge_gap=0)
        br_cv = kfold_cv_calibrate_ragtruth(records, n_splits=args.n_splits, bridge_gap=args.bridge_gap)
        res = {"dataset": "ragtruth", "preds": args.preds, "prob_key": args.prob_key, "no_bridge": raw_cv, "with_bridge": br_cv}

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
