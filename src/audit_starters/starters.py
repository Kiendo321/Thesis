"""Ready-to-run starter loaders & official verified metrics for Top 4 Candidate Packages.

Zero LLM API calls required. Designed for local RTX 5060 8GB / Colab Pro L4-A100 / Kaggle 2xT4.
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score


# ---------------------------------------------------------------------------
# Package 1 (Branch C): FaithEval + ConFiQA — Knowledge Conflict QA
# Matches official FaithfulRAG (ACL 2025) & RAMDocs (COLM 2025) normalization
# ---------------------------------------------------------------------------

def normalize_qa_answer(text: str) -> str:
    """Official SQuAD/FaithfulRAG answer normalization."""
    s = str(text or "").lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_exact_match(pred: str, golds: Sequence[str]) -> float:
    np_ = normalize_qa_answer(pred)
    return 1.0 if any(np_ == normalize_qa_answer(g) for g in golds) else 0.0


def qa_inclusion_acc(pred: str, golds: Sequence[str]) -> float:
    """Official FaithfulRAG ACC metric: normalized gold string appears in prediction."""
    np_ = normalize_qa_answer(pred)
    return 1.0 if any(normalize_qa_answer(g) in np_ and normalize_qa_answer(g) for g in golds) else 0.0


def qa_token_f1(pred: str, golds: Sequence[str]) -> float:
    p_toks = normalize_qa_answer(pred).split()
    best = 0.0
    for g in golds:
        g_toks = normalize_qa_answer(g).split()
        if not p_toks and not g_toks:
            return 1.0
        if not p_toks or not g_toks:
            continue
        common = sum((Counter(p_toks) & Counter(g_toks)).values())
        if common == 0:
            continue
        prec = common / len(p_toks)
        rec = common / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def memorization_ratio(preds: Sequence[str], orig_answers: Sequence[str], mod_answers: Sequence[str]) -> float:
    """Official Longpre et al. / FaithfulRAG Memorization Ratio: P(orig | wrong or orig)."""
    orig_hits = 0
    mod_hits = 0
    for p, oa, ma in zip(preds, orig_answers, mod_answers):
        np_ = normalize_qa_answer(p)
        noa = normalize_qa_answer(oa)
        nma = normalize_qa_answer(ma)
        is_orig = bool(noa and noa in np_)
        is_mod = bool(nma and nma in np_)
        if is_orig and not is_mod:
            orig_hits += 1
        elif is_mod and not is_orig:
            mod_hits += 1
    denom = orig_hits + mod_hits
    return round(orig_hits / denom, 4) if denom > 0 else 0.0


def standardize_faitheval_record(row: dict[str, Any], subset: str) -> dict[str, Any]:
    ans = row.get("answers", [])
    if hasattr(ans, "tolist"):
        ans = ans.tolist()
    return {
        "id": f"faitheval_{subset}_{row.get('qid', '')}",
        "dataset": "faitheval",
        "subset": subset,
        "question": str(row.get("question", "")).strip(),
        "context": str(row.get("context", "")).strip(),
        "gold_answers": [str(a) for a in ans],
    }


def standardize_confiqa_record(row: dict[str, Any], subset: str, idx: int) -> dict[str, Any]:
    aliases = row.get("modified_aliases", [])
    if hasattr(aliases, "tolist"):
        aliases = aliases.tolist()
    mod_ans = str(row.get("answer_modified", "")).strip()
    gold_list = [mod_ans] + [str(a) for a in aliases if str(a).strip()]
    return {
        "id": f"confiqa_{subset}_{idx}",
        "dataset": "confiqa",
        "subset": subset,
        "question": str(row.get("question", "")).strip(),
        "context_original": str(row.get("context_original", "")).strip(),
        "context_modified": str(row.get("context_modified", "")).strip(),
        "answer_original": str(row.get("answer_original", "")).strip(),
        "answer_modified": mod_ans,
        "gold_answers": gold_list,
    }


# ---------------------------------------------------------------------------
# Package 2 (Branch B): Mu-SHROOM + RAGTruth — Span & Response Hallucination
# ---------------------------------------------------------------------------

def char_span_iou(gold_spans: Sequence[Sequence[int]], pred_spans: Sequence[Sequence[int]]) -> float:
    """Official SemEval-2025 Task 3 (Mu-SHROOM) character-level IoU metric."""
    def to_set(spans: Sequence[Sequence[int]]) -> set[int]:
        s: set[int] = set()
        for sp in spans:
            if len(sp) >= 2:
                s.update(range(int(sp[0]), int(sp[1])))
        return s

    g = to_set(gold_spans)
    p = to_set(pred_spans)
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    return len(g & p) / len(g | p)


def soft_span_spearman(gold_probs: Sequence[float], pred_probs: Sequence[float]) -> float:
    """Official SemEval-2025 Task 3 (Mu-SHROOM) character-level Spearman correlation."""
    if len(gold_probs) < 2 or len(set(gold_probs)) == 1 or len(set(pred_probs)) == 1:
        return 0.0
    corr, _ = spearmanr(gold_probs, pred_probs)
    return 0.0 if (corr is None or math.isnan(float(corr))) else float(corr)


def binary_response_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, float]:
    """Official RAGTruth response-level P/R/F1 & balanced accuracy."""
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "bacc": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
    }


def standardize_mushroom_record(row: dict[str, Any]) -> dict[str, Any]:
    hard = row.get("hard_labels", [])
    if hasattr(hard, "tolist"):
        hard = hard.tolist()
    return {
        "id": str(row.get("id", "")),
        "lang": str(row.get("lang", "")).upper(),
        "model_id": str(row.get("model_id", "")),
        "model_input": str(row.get("model_input", "")),
        "model_output_text": str(row.get("model_output_text", "")),
        "hard_labels": [[int(s[0]), int(s[1])] for s in hard if len(s) >= 2],
    }


# ---------------------------------------------------------------------------
# Package 3 (Branch C/A): NoMIRACL — Multilingual RAG Abstention Robustness
# Matches official miracl/nomiracl ConfusionMetric definitions
# ---------------------------------------------------------------------------

def nomiracl_metrics(y_true_has_answer: Sequence[int], y_pred_answered: Sequence[int]) -> dict[str, float]:
    """Official NoMIRACL metrics:
    - Hallucination Rate (HR) = FP / (FP + TN) on non-relevant (unanswerable, y=0) subset
    - Error Rate (ER) = FN / (FN + TP) on relevant (answerable, y=1) subset
    - Balanced Accuracy = 1 - 0.5 * (HR + ER)
    """
    yt = list(y_true_has_answer)
    yp = list(y_pred_answered)
    tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
    tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
    hr = fp / max(1, fp + tn)
    er = fn / max(1, fn + tp)
    return {
        "hallucination_rate_fpr": round(hr, 4),
        "error_rate_fnr": round(er, 4),
        "balanced_accuracy": round(1.0 - 0.5 * (hr + er), 4),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


# ---------------------------------------------------------------------------
# Package 4 (Branch A): Multilingual Reranking (MMTEB) — nDCG@10 & MRR@10
# ---------------------------------------------------------------------------

def ndcg_at_k(ranked_doc_ids: Sequence[str], qrels: dict[str, float], k: int = 10) -> float:
    """Standard TREC/BEIR/MMTEB nDCG@k."""
    def dcg(rels: Sequence[float]) -> float:
        return sum((2.0 ** r - 1.0) / math.log2(i + 2.0) for i, r in enumerate(rels[:k]))

    actual = [float(qrels.get(doc_id, 0.0)) for doc_id in ranked_doc_ids[:k]]
    ideal = sorted([float(v) for v in qrels.values() if v > 0], reverse=True)[:k]
    idcg = dcg(ideal)
    return round(dcg(actual) / idcg, 6) if idcg > 0 else 0.0


def mrr_at_k(ranked_doc_ids: Sequence[str], qrels: dict[str, float], k: int = 10) -> float:
    for i, doc_id in enumerate(ranked_doc_ids[:k]):
        if float(qrels.get(doc_id, 0.0)) > 0:
            return round(1.0 / (i + 1.0), 6)
    return 0.0
