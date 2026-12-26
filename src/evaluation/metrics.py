"""Unified evaluation metrics & statistical tests (FROZEN after Stage 3).

Matches official MEMERAG balanced accuracy & adversarial imputation rules:
- Source: https://github.com/amazon-science/MEMERAG/blob/main/src/utils.py
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def extract_supported_label(raw_text: str) -> tuple[int | None, str]:
    """Extract binary faithfulness label from LLM output.

    Prioritizes XML <answer>...</answer> tag (official MEMERAG convention),
    then falls back to checking the last non-empty mention of 'not supported' / 'supported'.
    Returns (1, 'Supported'), (0, 'Not Supported'), or (None, 'PARSE_FAIL').
    """
    if not raw_text or not str(raw_text).strip():
        return None, "PARSE_FAIL"
    text = str(raw_text)

    # 1. Exact XML tag extraction (use the last <answer> tag if multiple appear)
    matches = re.findall(r"<answer>([\s\S]*?)</answer>", text, flags=re.IGNORECASE)
    if matches:
        for m in reversed(matches):
            norm = re.sub(r"[^a-z\s]", "", m.lower()).strip()
            norm = re.sub(r"\s+", " ", norm)
            if norm in ("not supported", "unsupported", "unfaithful", "no", "false", "0"):
                return 0, "Not Supported"
            if norm in ("supported", "faithful", "yes", "true", "1"):
                return 1, "Supported"
            if "not supported" in norm or "unsupported" in norm:
                return 0, "Not Supported"
            if "supported" in norm:
                return 1, "Supported"

    # 2. Fuzzy fallback on full text (check outside <rationale> first)
    cleaned = re.sub(r"<rationale>[\s\S]*?</rationale>", "", text, flags=re.IGNORECASE).strip()
    target = (cleaned if cleaned else text).lower()
    pos_hits = [m.start() for m in re.finditer(r"\bnot supported\b|\bunsupported\b", target)]
    sup_hits = [
        m.start()
        for m in re.finditer(r"\bsupported\b", target)
        if not target[max(0, m.start() - 4) : m.start()].endswith("not ")
    ]
    if pos_hits and (not sup_hits or max(pos_hits) > max(sup_hits)):
        return 0, "Not Supported"
    if sup_hits:
        return 1, "Supported"
    return None, "PARSE_FAIL"


def apply_adversarial_imputation(y_true: Sequence[int], y_pred: Sequence[int | None]) -> tuple[list[int], list[bool]]:
    """Official MEMERAG rule: invalid/unparsed predictions are mapped to the opposite of gold label."""
    imputed: list[int] = []
    failed: list[bool] = []
    for yt, yp in zip(y_true, y_pred):
        if yp not in (0, 1):
            imputed.append(0 if yt == 1 else 1)
            failed.append(True)
        else:
            imputed.append(int(yp))
            failed.append(False)
    return imputed, failed


def compute_metrics(
    y_true: Sequence[int],
    y_pred_raw: Sequence[int | None],
    langs: Sequence[str],
) -> dict:
    """Compute official BAcc and diagnostic metrics across languages."""
    assert len(y_true) == len(y_pred_raw) == len(langs) and len(y_true) > 0
    yt = [int(x) for x in y_true]
    yp, failed = apply_adversarial_imputation(yt, y_pred_raw)

    tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
    tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)

    rec_sup = tp / max(1, tp + fn)
    rec_not = tn / max(1, tn + fp)
    bacc = float(balanced_accuracy_score(yt, yp))
    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))

    by_lang: dict[str, tuple[list[int], list[int], list[bool]]] = defaultdict(lambda: ([], [], []))
    for a, b, f, l in zip(yt, yp, failed, langs):
        by_lang[l][0].append(a)
        by_lang[l][1].append(b)
        by_lang[l][2].append(f)

    per_lang_bacc: dict[str, float] = {}
    per_lang_detail: dict[str, dict] = {}
    for l in sorted(by_lang.keys()):
        lyt, lyp, lfail = by_lang[l]
        lb = float(balanced_accuracy_score(lyt, lyp))
        ltn = sum(1 for a, b in zip(lyt, lyp) if a == 0 and b == 0)
        lfp = sum(1 for a, b in zip(lyt, lyp) if a == 0 and b == 1)
        lfn = sum(1 for a, b in zip(lyt, lyp) if a == 1 and b == 0)
        ltp = sum(1 for a, b in zip(lyt, lyp) if a == 1 and b == 1)
        per_lang_bacc[l] = round(lb, 4)
        per_lang_detail[l] = {
            "n": len(lyt),
            "bacc": round(lb, 4),
            "recall_supported": round(ltp / max(1, ltp + lfn), 4),
            "recall_not_supported": round(ltn / max(1, ltn + lfp), 4),
            "parse_error_rate": round(sum(lfail) / len(lfail), 4),
            "tn": ltn,
            "fp": lfp,
            "fn": lfn,
            "tp": ltp,
        }

    lang_vals = list(per_lang_bacc.values())
    return {
        "n": len(yt),
        "bacc": round(bacc, 4),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "recall_supported": round(rec_sup, 4),
        "recall_not_supported": round(rec_not, 4),
        "fpr_unfaithful": round(1.0 - rec_sup, 4),
        "fnr_unfaithful": round(1.0 - rec_not, 4),
        "macro_lang_bacc": round(float(np.mean(lang_vals)), 4),
        "worst_lang_bacc": round(float(min(lang_vals)), 4),
        "cross_lingual_gap": round(float(max(lang_vals) - min(lang_vals)), 4),
        "per_lang_bacc": per_lang_bacc,
        "per_lang_detail": per_lang_detail,
        "parse_error_rate": round(sum(failed) / len(failed), 4),
        "parse_error_count": int(sum(failed)),
        "pred_pos_rate": round(sum(yp) / len(yp), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def paired_bootstrap_test(
    y_true: Sequence[int],
    pred_a_raw: Sequence[int | None],
    pred_b_raw: Sequence[int | None],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap significance test comparing BAcc(B) - BAcc(A)."""
    assert len(y_true) == len(pred_a_raw) == len(pred_b_raw)
    yt = np.asarray([int(x) for x in y_true], dtype=np.int64)
    pa, _ = apply_adversarial_imputation(yt.tolist(), pred_a_raw)
    pb, _ = apply_adversarial_imputation(yt.tolist(), pred_b_raw)
    a = np.asarray(pa, dtype=np.int64)
    b = np.asarray(pb, dtype=np.int64)

    def _bacc(y: np.ndarray, p: np.ndarray) -> float:
        pos = y == 1
        neg = y == 0
        r1 = float((p[pos] == 1).mean()) if pos.any() else 0.0
        r0 = float((p[neg] == 0).mean()) if neg.any() else 0.0
        return 0.5 * (r1 + r0)

    obs_a = _bacc(yt, a)
    obs_b = _bacc(yt, b)
    obs_delta = obs_b - obs_a

    rng = np.random.default_rng(seed)
    n = len(yt)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        deltas[i] = _bacc(yt[idx], b[idx]) - _bacc(yt[idx], a[idx])

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    # One-sided (B > A) and two-sided bootstrap p-values
    p_one_sided = float((deltas <= 0.0).mean())
    p_two_sided = float(min(1.0, 2.0 * min((deltas <= 0.0).mean(), (deltas >= 0.0).mean())))

    return {
        "n": n,
        "n_resamples": n_resamples,
        "seed": seed,
        "bacc_a": round(obs_a, 4),
        "bacc_b": round(obs_b, 4),
        "delta_bacc": round(obs_delta, 4),
        "ci_95": [round(float(ci_low), 4), round(float(ci_high), 4)],
        "p_value_one_sided": round(p_one_sided, 4),
        "p_value_two_sided": round(p_two_sided, 4),
    }
