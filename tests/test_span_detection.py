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


def _reference_max_pool_to_tokens(span_logits: torch.Tensor, span_mask: torch.Tensor) -> torch.Tensor:
    bsz, t_a, max_w = span_logits.shape
    probs = torch.sigmoid(span_logits.float()) * span_mask.float()
    tok_max = torch.zeros(bsz, t_a, device=span_logits.device, dtype=torch.float32)
    for b in range(bsz):
        for i in range(t_a):
            for k in range(min(max_w, t_a - i)):
                if span_mask[b, i, k]:
                    val = probs[b, i, k]
                    tok_max[b, i : i + k + 1] = torch.maximum(tok_max[b, i : i + k + 1], val)
    return tok_max


def test_vectorized_max_pool_exact_match():
    from src.span_detection.model import BoundedBiaffineHead

    torch.manual_seed(7)
    span_logits = torch.randn(3, 14, 6)
    span_mask = torch.ones(3, 14, 6, dtype=torch.bool)
    span_mask[1, 10:, :] = False
    for i in range(14):
        for k in range(6):
            if i + k >= 14:
                span_mask[:, i, k] = False
    fast = BoundedBiaffineHead.max_pool_to_tokens(span_logits, span_mask)
    ref = _reference_max_pool_to_tokens(span_logits, span_mask)
    assert torch.allclose(fast, ref, atol=1e-6)


def test_v3_preln_adaptive_fusion_and_cf_loss():
    from src.span_detection.train import build_optimizer_param_groups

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
        use_cross_verify=True,
        use_word_adapter=True,
        word_pre_ln=True,
        word_layerscale_init=0.01,
        use_biaffine=True,
        biaffine_dim=16,
        biaffine_max_width=6,
        biaffine_bias_init=-3.0,
        biaffine_fusion_mode="adaptive_residual",
        use_soft_iou=True,
        soft_iou_weight=0.25,
        use_response_gate=True,
        use_cf_loss=True,
        cf_weight=0.2,
        cf_margin=0.4,
    )
    model = CrossSpanMMBERT(cfg, dummy_backbone_config=dummy_cfg)
    model.eval()
    bsz, seq_len, t_a = 2, 24, 8
    input_ids = torch.randint(0, 256, (bsz, seq_len))
    attention_mask = torch.ones(bsz, seq_len, dtype=torch.long)
    role_ids = torch.zeros(bsz, seq_len, dtype=torch.long)
    role_ids[:, 10:14] = 1
    role_ids[:, 14:22] = 2
    ans_gather_idx = torch.arange(14, 14 + t_a).unsqueeze(0).expand(bsz, t_a)
    ans_gather_mask = torch.ones(bsz, t_a, dtype=torch.bool)
    word_group_ids = torch.tensor([[0, 0, 1, 2, 2, 3, 4, 5], [0, 1, 1, 2, 3, 3, 4, 5]])

    with torch.no_grad():
        out_eval = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            role_ids=role_ids,
            ans_gather_idx=ans_gather_idx,
            ans_gather_mask=ans_gather_mask,
            word_group_ids=word_group_ids,
        )
    # At step 0, fuse_alpha == 0.0 -> fused_probs MUST equal tok_probs exactly
    assert torch.allclose(out_eval["fused_probs"], out_eval["tok_probs"], atol=1e-6)
    assert float(out_eval["fuse_alpha"].item()) == 0.0

    # In train mode with labels, CF loss activates (single backbone pass) & fuse_alpha gets finite grad
    model.train()
    token_labels = torch.zeros(bsz, t_a)
    token_labels[0, 2:4] = 1.0
    span_labels = torch.zeros(bsz, t_a, 6)
    span_labels[0, 2, 1] = 1.0
    resp_labels = torch.tensor([1.0, 0.0])

    out_tr = model(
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
    assert "cf" in out_tr["loss_parts"]
    assert torch.isfinite(out_tr["loss"])
    out_tr["loss"].backward()
    assert model.fuse_alpha is not None and model.fuse_alpha.grad is not None
    assert torch.isfinite(model.fuse_alpha.grad)
    assert all((p.grad is None) or torch.isfinite(p.grad).all() for p in model.parameters())

    # Verify LLRD creates decaying learning rates across layers and zero WD on layer_scale
    groups = build_optimizer_param_groups(model, lr_backbone=3e-5, lr_head=1.5e-4, weight_decay=0.01, layer_lr_decay=0.9)
    lrs = sorted({g["lr"] for g in groups})
    assert len(lrs) >= 3
    assert max(lrs) == pytest.approx(1.5e-4)


def test_postprocess_and_significance():
    from src.span_detection.postprocess import (
        bridge_single_space_gaps,
        kfold_cv_calibrate_psiloqa,
        kfold_cv_calibrate_ragtruth,
    )
    from src.span_detection.significance import paired_bootstrap_psiloqa, paired_bootstrap_ragtruth

    cp = np.array([0.8, 0.8, 0.1, 0.8, 0.8, 0.0], dtype=np.float32)
    bridged = bridge_single_space_gaps(cp, "ab cd ", threshold=0.5, max_gap=1)
    assert bridged[2] >= 0.5
    assert bridged[5] == 0.0

    ps_base = []
    ps_cand = []
    rt_base = []
    rt_cand = []
    for i in range(10):
        lang = "en" if i < 5 else "hi"
        ps_base.append({
            "id": f"p{i}", "lang": lang, "answer_len": 10, "answer_text": "aa bb cc d",
            "gold_spans": [[0, 4]], "char_probs": np.array([0.7, 0.7, 0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32),
        })
        ps_cand.append({
            "id": f"p{i}", "lang": lang, "answer_len": 10, "answer_text": "aa bb cc d",
            "gold_spans": [[0, 4]], "char_probs": np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32),
        })
        rt_base.append({
            "id": f"r{i}", "task_type": "QA" if i < 5 else "Summary", "answer_len": 10, "context_len": 100 + i * 20,
            "answer_text": "aa bb cc d", "gold_spans": [[0, 4]], "gold_span_types": ["Evident Conflict"],
            "char_probs": np.array([0.6, 0.6, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), "resp_prob": 0.8,
        })
        rt_cand.append({
            "id": f"r{i}", "task_type": "QA" if i < 5 else "Summary", "answer_len": 10, "context_len": 100 + i * 20,
            "answer_text": "aa bb cc d", "gold_spans": [[0, 4]], "gold_span_types": ["Evident Conflict"],
            "char_probs": np.array([0.9, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), "resp_prob": 0.9,
        })

    cv_ps = kfold_cv_calibrate_psiloqa(ps_cand, n_splits=5, bridge_gap=1)
    assert cv_ps["global_cv"]["mean_iou"] == pytest.approx(1.0)
    cv_rt = kfold_cv_calibrate_ragtruth(rt_cand, n_splits=5, bridge_gap=1)
    assert cv_rt["global_cv"]["span_f1"] == pytest.approx(1.0)

    sig_ps = paired_bootstrap_psiloqa(ps_base, ps_cand, thr_base=0.5, thr_cand=0.5, n_boot=200, seed=42)
    assert sig_ps["delta"] > 0 and sig_ps["p_one_sided"] < 0.05
    sig_rt = paired_bootstrap_ragtruth(rt_base, rt_cand, thr_base=0.5, thr_cand=0.5, n_boot=200, seed=42)
    assert sig_rt["delta"] > 0 and sig_rt["p_one_sided"] < 0.05


def test_intra_word_consistency_and_msd():
    from src.span_detection.losses import IntraWordConsistencyLoss

    loss_fn = IntraWordConsistencyLoss()
    # Single-subword words only -> 0.0
    l_single = torch.tensor([[1.0, -1.0, 2.0, -2.0]], requires_grad=True)
    w_single = torch.tensor([[0, 1, 2, 3]])
    m_single = torch.ones(1, 4, dtype=torch.bool)
    assert loss_fn(l_single, w_single, m_single).item() == 0.0

    # Identical logits within multi-subword group -> 0.0
    l_same = torch.tensor([[2.0, 2.0, -1.0, -1.0]], requires_grad=True)
    w_pair = torch.tensor([[0, 0, 1, 1]])
    assert loss_fn(l_same, w_pair, m_single).item() == pytest.approx(0.0, abs=1e-7)

    # Differing logits inside same word -> positive finite loss with finite grads
    l_diff = torch.tensor([[3.0, -3.0, 0.0, 0.0]], requires_grad=True)
    v = loss_fn(l_diff, w_pair, m_single)
    assert v.item() > 0.0 and torch.isfinite(v)
    v.backward()
    assert torch.isfinite(l_diff.grad).all() and (l_diff.grad.abs().sum() > 0).item()

    # CrossSpanMMBERT with MSD=5 & word_cons_weight=0.15 adds 0 parameters
    dummy_cfg = ModernBertConfig(
        vocab_size=256, pad_token_id=0, cls_token_id=1, sep_token_id=2,
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=64,
    )
    cfg_base = CrossSpanConfig(cv_num_heads=4, use_cross_verify=True, use_word_adapter=True, word_pre_ln=True, msd_samples=1, word_cons_weight=0.0)
    cfg_msd = CrossSpanConfig(cv_num_heads=4, use_cross_verify=True, use_word_adapter=True, word_pre_ln=True, msd_samples=5, word_cons_weight=0.15)
    m_base = CrossSpanMMBERT(cfg_base, dummy_backbone_config=dummy_cfg)
    m_msd = CrossSpanMMBERT(cfg_msd, dummy_backbone_config=dummy_cfg)
    assert m_msd.count_parameters()["added"] == m_base.count_parameters()["added"]

    m_msd.train()
    bsz, seq_len, t_a = 2, 24, 8
    out = m_msd(
        input_ids=torch.randint(0, 256, (bsz, seq_len)),
        attention_mask=torch.ones(bsz, seq_len, dtype=torch.long),
        role_ids=torch.cat([torch.zeros(bsz, 10, dtype=torch.long), torch.ones(bsz, 4, dtype=torch.long), torch.full((bsz, 10), 2, dtype=torch.long)], dim=1),
        ans_gather_idx=torch.arange(14, 14 + t_a).unsqueeze(0).expand(bsz, t_a),
        ans_gather_mask=torch.ones(bsz, t_a, dtype=torch.bool),
        word_group_ids=torch.tensor([[0, 0, 1, 2, 2, 3, 4, 5], [0, 1, 1, 2, 3, 3, 4, 5]]),
        token_labels=torch.zeros(bsz, t_a),
    )
    assert "word_cons" in out["loss_parts"]
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all((p.grad is None) or torch.isfinite(p.grad).all() for p in m_msd.parameters())


def test_layer_mix_forward_backward():
    dummy_cfg = ModernBertConfig(
        vocab_size=256, pad_token_id=0, cls_token_id=1, sep_token_id=2,
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=64,
    )
    cfg_off = CrossSpanConfig(cv_num_heads=4, use_cross_verify=True, use_layer_mix=False)
    cfg_on = CrossSpanConfig(cv_num_heads=4, use_cross_verify=True, use_layer_mix=True)
    m_off = CrossSpanMMBERT(cfg_off, dummy_backbone_config=dummy_cfg)
    m_on = CrossSpanMMBERT(cfg_on, dummy_backbone_config=dummy_cfg)
    assert m_on.count_parameters()["added"] - m_off.count_parameters()["added"] == 3

    bsz, seq_len, t_a = 2, 24, 8
    out = m_on(
        input_ids=torch.randint(0, 256, (bsz, seq_len)),
        attention_mask=torch.ones(bsz, seq_len, dtype=torch.long),
        role_ids=torch.cat([torch.zeros(bsz, 10, dtype=torch.long), torch.ones(bsz, 4, dtype=torch.long), torch.full((bsz, 10), 2, dtype=torch.long)], dim=1),
        ans_gather_idx=torch.arange(14, 14 + t_a).unsqueeze(0).expand(bsz, t_a),
        ans_gather_mask=torch.ones(bsz, t_a, dtype=torch.bool),
        token_labels=torch.zeros(bsz, t_a),
    )
    assert "layer_mix_weights" in out
    assert pytest.approx(float(out["layer_mix_weights"].sum().item()), abs=1e-5) == 1.0
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m_on.layer_mix_logits is not None and m_on.layer_mix_logits.grad is not None
    assert torch.isfinite(m_on.layer_mix_logits.grad).all()


def test_layer_mix_applies_final_norm():
    dummy_cfg = ModernBertConfig(
        vocab_size=256, pad_token_id=0, cls_token_id=1, sep_token_id=2,
        hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, max_position_embeddings=64,
    )
    cfg = CrossSpanConfig(cv_num_heads=4, use_cross_verify=True, use_layer_mix=True)
    model = CrossSpanMMBERT(cfg, dummy_backbone_config=dummy_cfg)
    model.eval()
    assert hasattr(model.backbone, "final_norm")

    captured = {}
    def _hook(_mod, _inp, out):
        captured["seq_h"] = out.detach()

    # Check intermediate residual streams are explicitly normalized before blending
    # Inject a large scale on layer 1 hidden state via monkeypatching backbone forward
    orig_forward = model.backbone.forward
    from transformers.modeling_outputs import BaseModelOutput

    def _scaled_forward(*args, **kwargs):
        out = orig_forward(*args, **kwargs)
        # Simulate unnormalized ModernBERT residual magnitudes (~7000) on intermediate layers
        hs = list(out.hidden_states)
        hs[1] = hs[1] * 200.0
        hs[2] = hs[2] * 200.0
        return BaseModelOutput(last_hidden_state=out.last_hidden_state, hidden_states=tuple(hs))

    model.backbone.forward = _scaled_forward
    hook = model.cross_verify.q_proj.register_forward_pre_hook(lambda _m, inp: captured.setdefault("h_ans", inp[0].detach()))
    bsz, seq_len, t_a = 2, 24, 8
    out = model(
        input_ids=torch.randint(0, 256, (bsz, seq_len)),
        attention_mask=torch.ones(bsz, seq_len, dtype=torch.long),
        role_ids=torch.cat([torch.zeros(bsz, 10, dtype=torch.long), torch.ones(bsz, 4, dtype=torch.long), torch.full((bsz, 10), 2, dtype=torch.long)], dim=1),
        ans_gather_idx=torch.arange(14, 14 + t_a).unsqueeze(0).expand(bsz, t_a),
        ans_gather_mask=torch.ones(bsz, t_a, dtype=torch.bool),
        token_labels=torch.zeros(bsz, t_a),
    )
    hook.remove()
    model.backbone.forward = orig_forward
    assert torch.isfinite(out["loss"])
    assert captured["h_ans"].abs().max().item() < 50.0, f"Unnormalized state leaked: {captured['h_ans'].abs().max()}"
    out["loss"].backward()
    assert torch.isfinite(model.layer_mix_logits.grad).all()


def test_adaptive_logit_fusion_and_lr_mult():
    from src.span_detection.model import BoundedBiaffineHead
    from src.span_detection.train import build_optimizer_param_groups

    # Verify vectorized max_pool_logits_to_tokens matches brute-force loop
    torch.manual_seed(0)
    bsz, t_a, w = 2, 10, 5
    span_logits = torch.randn(bsz, t_a, w) * 3.0 - 4.0
    span_mask = torch.zeros(bsz, t_a, w, dtype=torch.bool)
    for b in range(bsz):
        max_len = t_a if b == 0 else 7
        for i in range(max_len):
            for k in range(w):
                if i + k < max_len:
                    span_mask[b, i, k] = True

    vec = BoundedBiaffineHead.max_pool_logits_to_tokens(span_logits, span_mask)
    ref = torch.full((bsz, t_a), -20.0)
    for b in range(bsz):
        for i in range(t_a):
            for k in range(w):
                if span_mask[b, i, k]:
                    val = float(span_logits[b, i, k])
                    for t in range(i, i + k + 1):
                        if val > ref[b, t]:
                            ref[b, t] = val
    assert torch.allclose(vec, ref, atol=1e-5)

    # Verify adaptive_logit forward/backward + non-zero fuse_alpha grad + LR multiplier group
    dummy_cfg = ModernBertConfig(
        vocab_size=256, pad_token_id=0, cls_token_id=1, sep_token_id=2,
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=64,
    )
    cfg = CrossSpanConfig(
        cv_num_heads=4, use_cross_verify=True, use_word_adapter=True, word_pre_ln=True,
        use_biaffine=True, biaffine_dim=16, biaffine_max_width=6, biaffine_bias_init=-7.5,
        biaffine_fusion_mode="adaptive_logit", fuse_alpha_init=0.1, fuse_alpha_lr_mult=20.0,
    )
    model = CrossSpanMMBERT(cfg, dummy_backbone_config=dummy_cfg)
    model.train()
    bsz, seq_len, t_a = 2, 24, 8
    out = model(
        input_ids=torch.randint(0, 256, (bsz, seq_len)),
        attention_mask=torch.ones(bsz, seq_len, dtype=torch.long),
        role_ids=torch.cat([torch.zeros(bsz, 10, dtype=torch.long), torch.ones(bsz, 4, dtype=torch.long), torch.full((bsz, 10), 2, dtype=torch.long)], dim=1),
        ans_gather_idx=torch.arange(14, 14 + t_a).unsqueeze(0).expand(bsz, t_a),
        ans_gather_mask=torch.ones(bsz, t_a, dtype=torch.bool),
        word_group_ids=torch.tensor([[0, 0, 1, 2, 2, 3, 4, 5], [0, 1, 1, 2, 3, 3, 4, 5]]),
        token_labels=torch.tensor([[0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 8]),
        span_labels=torch.zeros(bsz, t_a, 6),
    )
    assert "fused_logits" in out and "fuse_alpha" in out
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.fuse_alpha is not None and model.fuse_alpha.grad is not None
    assert model.fuse_alpha.grad.abs().item() > 0.0

    groups = build_optimizer_param_groups(model, lr_backbone=3e-5, lr_head=1.5e-4, weight_decay=0.01, fuse_alpha_lr_mult=20.0)
    alpha_groups = [g for g in groups if any(p is model.fuse_alpha for p in g["params"])]
    assert len(alpha_groups) == 1
    assert alpha_groups[0]["lr"] == pytest.approx(1.5e-4 * 20.0)
    assert alpha_groups[0]["weight_decay"] == 0.0


def test_lme_response_gate_length_invariance():
    # Length-invariant Log-Mean-Exp on constant -2.0 logits for T_A=20 vs T_A=300 must both equal -2.0
    tau = 4.0
    for t_a in (20, 300):
        z = torch.full((1, t_a), -2.0)
        mask = torch.ones(1, t_a, dtype=torch.bool)
        lse = torch.logsumexp(tau * z.masked_fill(~mask, -1e4), dim=-1) / tau
        lme = lse - torch.log(mask.float().sum(dim=-1).clamp(min=1.0)) / tau
        assert lme.item() == pytest.approx(-2.0, abs=1e-5)

    # detach_resp_lse=True must block resp_loss gradient from flowing into token_head
    dummy_cfg = ModernBertConfig(
        vocab_size=256, pad_token_id=0, cls_token_id=1, sep_token_id=2,
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=64,
    )
    cfg = CrossSpanConfig(
        cv_num_heads=4, use_response_gate=True, resp_lse_length_norm=True, detach_resp_lse=True,
    )
    model = CrossSpanMMBERT(cfg, dummy_backbone_config=dummy_cfg)
    bsz, seq_len, t_a = 2, 24, 8
    out = model(
        input_ids=torch.randint(0, 256, (bsz, seq_len)),
        attention_mask=torch.ones(bsz, seq_len, dtype=torch.long),
        role_ids=torch.cat([torch.zeros(bsz, 10, dtype=torch.long), torch.ones(bsz, 4, dtype=torch.long), torch.full((bsz, 10), 2, dtype=torch.long)], dim=1),
        ans_gather_idx=torch.arange(14, 14 + t_a).unsqueeze(0).expand(bsz, t_a),
        ans_gather_mask=torch.ones(bsz, t_a, dtype=torch.bool),
    )
    loss_resp_only = torch.nn.functional.binary_cross_entropy_with_logits(out["resp_logits"], torch.tensor([1.0, 0.0]))
    loss_resp_only.backward()
    assert model.token_head.weight.grad is None or model.token_head.weight.grad.abs().sum().item() == 0.0
    assert model.resp_proj.weight.grad is not None and model.resp_proj.weight.grad.abs().sum().item() > 0.0


def test_bottleneck_cross_verify_and_cf_loss():
    dummy_cfg = ModernBertConfig(
        vocab_size=256, pad_token_id=0, cls_token_id=1, sep_token_id=2,
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=64,
    )
    cfg_full = CrossSpanConfig(cv_num_heads=4, use_cross_verify=True, cv_dim=None, use_cf_loss=True)
    cfg_lite = CrossSpanConfig(cv_num_heads=4, use_cross_verify=True, cv_dim=16, use_cf_loss=True, use_layer_mix=True)
    m_full = CrossSpanMMBERT(cfg_full, dummy_backbone_config=dummy_cfg)
    m_lite = CrossSpanMMBERT(cfg_lite, dummy_backbone_config=dummy_cfg)
    assert m_lite.count_parameters()["added"] < m_full.count_parameters()["added"]

    bsz, seq_len, t_a = 2, 24, 8
    out = m_lite(
        input_ids=torch.randint(0, 256, (bsz, seq_len)),
        attention_mask=torch.ones(bsz, seq_len, dtype=torch.long),
        role_ids=torch.cat([torch.zeros(bsz, 10, dtype=torch.long), torch.ones(bsz, 4, dtype=torch.long), torch.full((bsz, 10), 2, dtype=torch.long)], dim=1),
        ans_gather_idx=torch.arange(14, 14 + t_a).unsqueeze(0).expand(bsz, t_a),
        ans_gather_mask=torch.ones(bsz, t_a, dtype=torch.bool),
        token_labels=torch.zeros(bsz, t_a),
    )
    assert "cf" in out["loss_parts"]
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert all((p.grad is None) or torch.isfinite(p.grad).all() for p in m_lite.parameters())

