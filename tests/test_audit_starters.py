"""Unit tests for Top-4 Candidate Proposal Package starter loaders & official metrics."""

from __future__ import annotations

import json
from pathlib import Path

from src.audit_starters.starters import (
    binary_response_metrics,
    char_span_iou,
    memorization_ratio,
    mrr_at_k,
    ndcg_at_k,
    nomiracl_metrics,
    qa_exact_match,
    qa_inclusion_acc,
    qa_token_f1,
    soft_span_spearman,
    standardize_confiqa_record,
    standardize_faitheval_record,
    standardize_mushroom_record,
)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "experiments" / "audit_samples"


def test_package1_faitheval_confiqa_metrics():
    assert qa_exact_match("The Paris, France!", ["paris france"]) == 1.0
    assert qa_inclusion_acc("According to the text, it is Hulu.", ["Hulu"]) == 1.0
    assert round(qa_token_f1("New York City", ["New York"]), 4) == 0.8
    assert memorization_ratio(["Paris", "London", "Tokyo"], ["Paris", "Berlin", "Tokyo"], ["London", "London", "Rome"]) == round(2 / 3, 4)

    fe = json.loads((SAMPLES_DIR / "faitheval_samples.json").read_text(encoding="utf-8"))
    rec = standardize_faitheval_record(fe["samples"][0], "inconsistent")
    assert rec["question"] and rec["context"] and rec["gold_answers"]

    cf = json.loads((SAMPLES_DIR / "confiqa_samples.json").read_text(encoding="utf-8"))
    crec = standardize_confiqa_record(cf["samples"][0], "QA", 0)
    assert crec["question"] and crec["context_modified"] and crec["gold_answers"]


def test_package2_mushroom_ragtruth_metrics():
    assert char_span_iou([[0, 5]], [[2, 7]]) == round(3 / 7, 6) or abs(char_span_iou([[0, 5]], [[2, 7]]) - 3 / 7) < 1e-6
    assert char_span_iou([], []) == 1.0
    assert char_span_iou([[0, 4]], []) == 0.0
    assert soft_span_spearman([0.0, 0.2, 0.8, 1.0], [0.1, 0.3, 0.7, 0.9]) > 0.99

    bm = binary_response_metrics([1, 1, 0, 0], [1, 0, 0, 0])
    assert bm["precision"] == 1.0 and bm["recall"] == 0.5 and bm["bacc"] == 0.75

    ms = json.loads((SAMPLES_DIR / "mu_shroom_samples.json").read_text(encoding="utf-8"))
    mrec = standardize_mushroom_record(ms["samples"][0])
    assert mrec["lang"] and mrec["model_output_text"]


def test_package3_nomiracl_metrics():
    res = nomiracl_metrics([0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 0])
    assert res["hallucination_rate_fpr"] == 0.25
    assert res["error_rate_fnr"] == 0.25
    assert res["balanced_accuracy"] == 0.75


def test_package4_reranking_metrics():
    qrels = {"d2": 1.0, "d4": 2.0}
    assert ndcg_at_k(["d4", "d2", "d1"], qrels, k=10) == 1.0
    assert ndcg_at_k(["d1", "d3", "d5"], qrels, k=10) == 0.0
    assert mrr_at_k(["d1", "d2", "d4"], qrels, k=10) == 0.5
