"""Unit tests for CrossSpan-mmBERT metrics, projection, losses, and forward/backward passes."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import ModernBertConfig

from src.span_detection.losses import (
    BoundedBiaffineSpanFocalLoss,
    DifferentiableSoftIoULoss,
    FocalBCEWithLogitsLoss,
)
from src.span_detection.metrics import (
    compute_psiloqa_metrics,
    compute_ragtruth_metrics,
    compute_sample_iou,
    compute_span_fragmentation,
    project_token_probs_to_char_probs,
    spans_to_char_mask,
)
from src.span_detection.model import CrossSpanConfig, CrossSpanMMBERT


def test_sample_iou_edge_cases():
    empty = np.zeros(10, dtype=bool)
    non_empty = spans_to_char_mask([[2, 6]], 10)
    assert compute_sample_iou(empty, empty) == 1.0
    assert compute_sample_iou(empty, non_empty) == 0.0
    assert compute_sample_iou(non_empty, empty) == 0.0
    partial = spans_to_char_mask([[4, 8]], 10)
    assert pytest.approx(compute_sample_iou(non_empty, partial), abs=1e-6) == 2.0 / 6.0


def test_projection_multilingual_strings():
    # Latin, CJK, Arabic offsets
    text = "Hanoi 1010 北京 مرحبا"
    offsets = [(0, 5), (6, 10), (11, 12), (12, 13), (14, 19)]
    probs = [0.1, 0.9, 0.2, 0.8, 0.7]
    char_probs = project_token_probs_to_char_probs(probs, offsets, len(text))
    assert char_probs.shape == (len(text),)
    assert np.allclose(char_probs[6:10], 0.9)
    assert np.allclose(char_probs[12:13], 0.8)
    assert np.allclose(char_probs[14:19], 0.7)
    assert char_probs[5] == 0.0


def test_psiloqa_metrics_macro_and_gap():
    records = [
        {
            "lang": "en",
            "answer_len": 10,
            "answer_text": "ab cd ef g",
            "gold_spans": [[0, 4]],
            "char_probs": [0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        },
        {
            "lang": "cs",
            "answer_len": 10,
            "answer_text": "ab cd ef g",
            "gold_spans": [[0, 5]],
            "char_probs": [0.8, 0.1, 0.8, 0.1, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
    ]
    res = compute_psiloqa_metrics(records, threshold=0.5)
    assert pytest.approx(res["en_iou"], abs=1e-6) == 1.0
    assert pytest.approx(res["en_ap"], abs=1e-6) == 1.0
    assert pytest.approx(res["per_lang"]["cs"]["iou"], abs=1e-6) == 0.6
    assert res["short_span_frag_rate"] == 0.5  # cs span fragmented into 3 runs


def test_ragtruth_metrics_separation():
    records = [
        {
            "task_type": "QA",
            "answer_len": 10,
            "context_len": 100,
            "gold_spans": [[0, 4]],
            "gold_span_types": ["Evident Conflict"],
            "char_probs": [0.9, 0.9, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "resp_prob": 0.9,
        },
        {
            "task_type": "Summary",
            "answer_len": 10,
            "context_len": 500,
            "gold_spans": [[2, 6]],
            "gold_span_types": ["Subtle Baseless Info"],
            "char_probs": [0.0, 0.0, 0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0],
            "resp_prob": 0.8,
        },
        {
            "task_type": "Data2txt",
            "answer_len": 10,
            "context_len": 300,
            "gold_spans": [],
            "gold_span_types": [],
            "char_probs": [0.6] + [0.0] * 9,
            "resp_prob": 0.2,
        },
    ]
    res = compute_ragtruth_metrics(records, threshold=0.5, resp_threshold=0.5)
    # Without resp gate Data2txt would be FP; with resp_threshold=0.5 it is cleanly filtered
    assert pytest.approx(res["conflict_char_recall"], abs=1e-6) == 0.5
    assert pytest.approx(res["baseless_char_recall"], abs=1e-6) == 1.0
    assert pytest.approx(res["example_f1"], abs=1e-6) == 1.0
    assert pytest.approx(res["long_ctx_span_f1"], abs=1e-6) == 1.0


def test_losses_no_nan_empty_and_mixed():
    logits = torch.randn(3, 12, requires_grad=True)
    targets = torch.zeros(3, 12)
    targets[0, 2:5] = 1.0
    mask = torch.ones(3, 12, dtype=torch.bool)
    mask[2, 8:] = False

    l_f = FocalBCEWithLogitsLoss(gamma=2.0)(logits, targets, mask)
    l_iou = DifferentiableSoftIoULoss(mode="batch_micro")(logits, targets, mask)
    total = l_f + 0.25 * l_iou
    assert torch.isfinite(total)
    total.backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad.abs().sum() > 0).item()

    # All-clean batch in batch_micro mode must return exact 0.0 without singular penalty
    clean_logits = torch.randn(2, 8, requires_grad=True)
    clean_targets = torch.zeros(2, 8)
    clean_mask = torch.ones(2, 8, dtype=torch.bool)
    l_clean = DifferentiableSoftIoULoss(mode="batch_micro")(clean_logits, clean_targets, clean_mask)
    assert l_clean.item() == 0.0
    l_clean.backward()
    assert torch.isfinite(clean_logits.grad).all()

    span_l = torch.randn(2, 10, 6, requires_grad=True)
    span_t = torch.zeros(2, 10, 6)
    span_t[0, 1, 2] = 1.0
    span_m = torch.ones(2, 10, 6, dtype=torch.bool)
    l_bi = BoundedBiaffineSpanFocalLoss()(span_l, span_t, span_m)
    assert torch.isfinite(l_bi)
    l_bi.backward()
    assert torch.isfinite(span_l.grad).all()


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        dict(use_focal_bce=False, use_soft_iou=False, use_cross_verify=False, use_word_adapter=False, use_biaffine=False, use_response_gate=False),
        dict(use_focal_bce=True, use_soft_iou=True, use_cross_verify=False, use_word_adapter=False, use_biaffine=False, use_response_gate=False),
        dict(use_focal_bce=True, use_soft_iou=True, use_cross_verify=True, use_word_adapter=False, use_biaffine=False, use_response_gate=False),
        dict(use_focal_bce=True, use_soft_iou=True, use_cross_verify=True, use_word_adapter=True, use_biaffine=True, use_response_gate=False),
        dict(use_focal_bce=True, use_soft_iou=True, use_cross_verify=True, use_word_adapter=True, use_biaffine=True, use_response_gate=True),
    ],
)
def test_crossspan_mmbert_ablation_forward_backward(cfg_kwargs):
    dummy_cfg = ModernBertConfig(
        vocab_size=256,
        pad_token_id=0,
        cls_token_id=1,
        sep_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
    )
    cfg = CrossSpanConfig(
        cv_num_heads=4,
        biaffine_dim=16,
        biaffine_max_width=6,
        **cfg_kwargs,
    )
    model = CrossSpanMMBERT(cfg, dummy_backbone_config=dummy_cfg)
    bsz, seq_len, t_a = 2, 24, 8
    input_ids = torch.randint(0, 256, (bsz, seq_len))
    attention_mask = torch.ones(bsz, seq_len, dtype=torch.long)
    role_ids = torch.zeros(bsz, seq_len, dtype=torch.long)
    role_ids[:, 10:14] = 1
    role_ids[:, 14:22] = 2
    ans_gather_idx = torch.arange(14, 14 + t_a).unsqueeze(0).expand(bsz, t_a)
    ans_gather_mask = torch.ones(bsz, t_a, dtype=torch.bool)
    ans_gather_mask[1, 6:] = False
    word_group_ids = torch.tensor([[0, 0, 1, 2, 2, 3, 4, 5], [0, 1, 1, 2, 3, 3, -1, -1]])
    token_labels = torch.zeros(bsz, t_a)
    token_labels[0, 2:4] = 1.0
    span_labels = torch.zeros(bsz, t_a, 6)
    span_labels[0, 2, 1] = 1.0
    resp_labels = torch.tensor([1.0, 0.0])

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        role_ids=role_ids,
        ans_gather_idx=ans_gather_idx,
        ans_gather_mask=ans_gather_mask,
        word_group_ids=word_group_ids,
        token_labels=token_labels,
        span_labels=span_labels,
        resp_labels=resp_labels,
    )
    assert out["fused_probs"].shape == (bsz, t_a)
    assert torch.isfinite(out["loss"])
    assert out["fused_probs"].min() >= 0.0 and out["fused_probs"].max() <= 1.0
    out["loss"].backward()
    grads_ok = all(
        (p.grad is None) or torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    assert grads_ok
