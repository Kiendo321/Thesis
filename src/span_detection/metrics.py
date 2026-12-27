"""Official metrics & character-level projection for PsiloQA and RAGTruth.

Strictly separates metrics across benchmarks (never mixing IoU, AP, Span-F1, Example-F1):
- PsiloQA: per-sample character IoU (empty/empty=1.0, one-empty=0.0) macro-averaged
  per language then macro across languages; micro character-level Average Precision (AP)
  per language then macro across languages; AP - IoU gap; weak-4 (cs, eu, de, fr) IoU.
- RAGTruth: micro character-level Precision / Recall / Span-F1 overall & per task
  (QA, Data2txt, Summary); binary Example-F1 overall & per task; diagnostic Recall
  split by Conflict vs Baseless spans and long-context top-quartile Span-F1.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, f1_score


WEAK_4_LANGS = ("cs", "eu", "de", "fr")


def spans_to_char_mask(spans: Sequence[Sequence[int]], length: int) -> np.ndarray:
    """Convert half-open character intervals [start, end) to a boolean mask."""
    mask = np.zeros(max(0, int(length)), dtype=bool)
    if length <= 0:
        return mask
    for span in spans:
        if len(span) < 2:
            continue
        s = max(0, min(length, int(span[0])))
        e = max(0, min(length, int(span[1])))
        if e > s:
            mask[s:e] = True
    return mask


def mask_to_spans(mask: np.ndarray) -> list[list[int]]:
    """Convert a 1D boolean character mask to contiguous half-open spans."""
    spans: list[list[int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i + 1
            while j < n and mask[j]:
                j += 1
            spans.append([i, j])
            i = j
        else:
            i += 1
    return spans


def project_token_probs_to_char_probs(
    token_probs: Sequence[float],
    answer_offsets: Sequence[tuple[int, int]],
    answer_len: int,
) -> np.ndarray:
    """Project subword token probabilities onto answer character positions.

    Takes max over overlapping subwords (safe for combining tokens & CJK/Arabic).
    """
    char_probs = np.zeros(max(0, int(answer_len)), dtype=np.float32)
    if answer_len <= 0:
        return char_probs
    for prob, (s, e) in zip(token_probs, answer_offsets):
        s_clamped = max(0, min(answer_len, int(s)))
        e_clamped = max(0, min(answer_len, int(e)))
        if e_clamped > s_clamped:
            p = float(prob)
            if p > 0.0:
                char_probs[s_clamped:e_clamped] = np.maximum(
                    char_probs[s_clamped:e_clamped], p
                )
    return char_probs


def compute_sample_iou(gold_mask: np.ndarray, pred_mask: np.ndarray) -> float:
    """Official PsiloQA / Mu-SHROOM sample-level character IoU."""
    inter = int(np.logical_and(gold_mask, pred_mask).sum())
    union = int(np.logical_or(gold_mask, pred_mask).sum())
    if union == 0:
        return 1.0
    return float(inter / union)


def compute_span_fragmentation(gold_spans: Sequence[Sequence[int]], pred_mask: np.ndarray) -> tuple[int, int]:
    """Count (fragmented_short_gold_spans, total_short_gold_spans) for spans < 5 words.

    A gold span is considered fragmented if it has >=2 disconnected predicted positive
    segments overlapping it inside the span boundaries.
    """
    frag = 0
    total = 0
    n = len(pred_mask)
    for sp in gold_spans:
        if len(sp) < 2:
            continue
        s = max(0, min(n, int(sp[0])))
        e = max(0, min(n, int(sp[1])))
        if e <= s:
            continue
        total += 1
        sub = pred_mask[s:e]
        runs = 0
        in_run = False
        for v in sub:
            if v and not in_run:
                runs += 1
                in_run = True
            elif not v:
                in_run = False
        if runs >= 2:
            frag += 1
    return frag, total


def compute_psiloqa_metrics(
    records: Sequence[dict[str, Any]],
    threshold: float = 0.5,
    per_lang_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute official PsiloQA metrics across languages.

    Each record requires:
      - `lang`: language code
      - `answer_len`: int
      - `gold_spans`: list of [start, end)
      - `char_probs`: 1D array/list of length `answer_len` (float in [0, 1])
      - optional `answer_text`: str (for short-span fragmentation slice)
    """
    by_lang_iou: dict[str, list[float]] = defaultdict(list)
    by_lang_y: dict[str, list[np.ndarray]] = defaultdict(list)
    by_lang_p: dict[str, list[np.ndarray]] = defaultdict(list)
    short_frag = 0
    short_total = 0

    for rec in records:
        lang = str(rec["lang"])
        ans_len = int(rec["answer_len"])
        gold_spans = rec["gold_spans"]
        char_probs = np.asarray(rec["char_probs"], dtype=np.float32)
        if char_probs.shape[0] != ans_len:
            raise ValueError(f"char_probs length {char_probs.shape[0]} != answer_len {ans_len}")

        thr = per_lang_thresholds.get(lang, threshold) if per_lang_thresholds else threshold
        gold_mask = spans_to_char_mask(gold_spans, ans_len)
        pred_mask = char_probs >= thr

        by_lang_iou[lang].append(compute_sample_iou(gold_mask, pred_mask))
        by_lang_y[lang].append(gold_mask.astype(np.uint8))
        by_lang_p[lang].append(char_probs)

        ans_text = rec.get("answer_text")
        if ans_text is not None:
            short_spans = [
                sp for sp in gold_spans
                if len(sp) >= 2 and len(ans_text[max(0, int(sp[0])):min(ans_len, int(sp[1]))].split()) < 5
            ]
            if short_spans:
                f_c, t_c = compute_span_fragmentation(short_spans, pred_mask)
                short_frag += f_c
                short_total += t_c

    per_lang: dict[str, dict[str, float]] = {}
    ious: list[float] = []
    aps: list[float] = []

    for lang in sorted(by_lang_iou.keys()):
        lang_iou = float(np.mean(by_lang_iou[lang]))
        y_all = np.concatenate(by_lang_y[lang]) if by_lang_y[lang] else np.zeros(0, dtype=np.uint8)
        p_all = np.concatenate(by_lang_p[lang]) if by_lang_p[lang] else np.zeros(0, dtype=np.float32)
        if y_all.size > 0 and y_all.sum() > 0:
            lang_ap = float(average_precision_score(y_all, p_all))
        else:
            lang_ap = float("nan")
        per_lang[lang] = {
            "n": len(by_lang_iou[lang]),
            "iou": lang_iou,
            "ap": lang_ap,
            "ap_minus_iou": (lang_ap - lang_iou) if not np.isnan(lang_ap) else float("nan"),
        }
        ious.append(lang_iou)
        if not np.isnan(lang_ap):
            aps.append(lang_ap)

    mean_iou = float(np.mean(ious)) if ious else 0.0
    mean_ap = float(np.mean(aps)) if aps else 0.0
    weak_ious = [per_lang[l]["iou"] for l in WEAK_4_LANGS if l in per_lang]
    return {
        "threshold": threshold,
        "mean_iou": mean_iou,
        "mean_ap": mean_ap,
        "ap_minus_iou": mean_ap - mean_iou,
        "weak4_iou": float(np.mean(weak_ious)) if weak_ious else float("nan"),
        "en_iou": per_lang["en"]["iou"] if "en" in per_lang else float("nan"),
        "en_ap": per_lang["en"]["ap"] if "en" in per_lang else float("nan"),
        "short_span_frag_rate": float(short_frag / short_total) if short_total > 0 else 0.0,
        "short_span_total": short_total,
        "per_lang": per_lang,
    }


def _safe_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1)}


def compute_ragtruth_metrics(
    records: Sequence[dict[str, Any]],
    threshold: float = 0.5,
    resp_threshold: float | None = None,
) -> dict[str, Any]:
    """Compute official RAGTruth metrics with strict Span-F1 vs Example-F1 separation.

    Each record requires:
      - `task_type`: str ('QA', 'Data2txt', 'Summary')
      - `answer_len`: int
      - `context_len`: int
      - `gold_spans`: list of [start, end)
      - `gold_span_types`: list of str (same length as `gold_spans`)
      - `char_probs`: 1D array/list of length `answer_len`
      - optional `resp_prob`: float (predicted probability response has >=1 hallucination)
    """
    counts = defaultdict(lambda: [0, 0, 0])  # tp, fp, fn
    ex_y: dict[str, list[int]] = defaultdict(list)
    ex_p: dict[str, list[int]] = defaultdict(list)
    all_ex_y: list[int] = []
    all_ex_p: list[int] = []

    conflict_hit, conflict_tot = 0, 0
    baseless_hit, baseless_tot = 0, 0

    ctx_lens = np.array([int(r.get("context_len", 0)) for r in records], dtype=np.int64)
    q75 = float(np.percentile(ctx_lens, 75)) if ctx_lens.size > 0 else 0.0
    long_counts = [0, 0, 0]

    for rec in records:
        task = str(rec.get("task_type", "Unknown"))
        ans_len = int(rec["answer_len"])
        ctx_len = int(rec.get("context_len", 0))
        gold_spans = rec["gold_spans"]
        gold_types = rec.get("gold_span_types", ["Unknown"] * len(gold_spans))
        char_probs = np.asarray(rec["char_probs"], dtype=np.float32)

        gold_mask = spans_to_char_mask(gold_spans, ans_len)
        pred_mask = char_probs >= threshold

        if resp_threshold is not None and rec.get("resp_prob") is not None:
            if float(rec["resp_prob"]) < resp_threshold:
                pred_mask = np.zeros(ans_len, dtype=bool)
            pred_ex = int(float(rec["resp_prob"]) >= resp_threshold)
        else:
            pred_ex = int(pred_mask.any())

        gold_ex = int(gold_mask.any())
        ex_y[task].append(gold_ex)
        ex_p[task].append(pred_ex)
        all_ex_y.append(gold_ex)
        all_ex_p.append(pred_ex)

        tp = int(np.logical_and(gold_mask, pred_mask).sum())
        fp = int(np.logical_and(~gold_mask, pred_mask).sum())
        fn = int(np.logical_and(gold_mask, ~pred_mask).sum())

        for key in ("ALL", task):
            counts[key][0] += tp
            counts[key][1] += fp
            counts[key][2] += fn

        if ctx_len >= q75 and q75 > 0:
            long_counts[0] += tp
            long_counts[1] += fp
            long_counts[2] += fn

        # Character-level recall split by Conflict vs Baseless
        for sp, stype in zip(gold_spans, gold_types):
            if len(sp) < 2:
                continue
            s = max(0, min(ans_len, int(sp[0])))
            e = max(0, min(ans_len, int(sp[1])))
            if e <= s:
                continue
            hit = int(pred_mask[s:e].sum())
            tot = e - s
            st_low = str(stype).lower()
            if "conflict" in st_low:
                conflict_hit += hit
                conflict_tot += tot
            elif "baseless" in st_low:
                baseless_hit += hit
                baseless_tot += tot

    overall_span = _safe_prf(*counts["ALL"])
    overall_ex_f1 = float(f1_score(all_ex_y, all_ex_p, zero_division=0)) if all_ex_y else 0.0

    per_task: dict[str, dict[str, float]] = {}
    for task in sorted(k for k in counts.keys() if k != "ALL"):
        prf = _safe_prf(*counts[task])
        per_task[task] = {
            "n": len(ex_y[task]),
            "span_precision": prf["precision"],
            "span_recall": prf["recall"],
            "span_f1": prf["f1"],
            "example_f1": float(f1_score(ex_y[task], ex_p[task], zero_division=0)),
        }

    long_prf = _safe_prf(*long_counts)
    return {
        "threshold": threshold,
        "resp_threshold": resp_threshold,
        "span_precision": overall_span["precision"],
        "span_recall": overall_span["recall"],
        "span_f1": overall_span["f1"],
        "example_f1": overall_ex_f1,
        "long_ctx_q75_chars": q75,
        "long_ctx_span_f1": long_prf["f1"],
        "conflict_char_recall": float(conflict_hit / conflict_tot) if conflict_tot > 0 else float("nan"),
        "baseless_char_recall": float(baseless_hit / baseless_tot) if baseless_tot > 0 else float("nan"),
        "per_task": per_task,
    }


def tune_global_threshold(
    records: Sequence[dict[str, Any]],
    metric_fn_name: str,
    grid: Sequence[float] | None = None,
) -> float:
    """Grid-search threshold on calibration/dev records."""
    candidates = list(grid) if grid is not None else [round(x, 2) for x in np.linspace(0.20, 0.80, 13)]
    best_thr = 0.5
    best_score = -1.0
    for thr in candidates:
        if metric_fn_name == "psiloqa":
            score = compute_psiloqa_metrics(records, threshold=thr)["mean_iou"]
        elif metric_fn_name == "ragtruth":
            score = compute_ragtruth_metrics(records, threshold=thr)["span_f1"]
        else:
            raise ValueError(f"Unknown metric_fn_name: {metric_fn_name}")
        if score > best_score:
            best_score = score
            best_thr = thr
    return float(best_thr)
