"""CrossSpan-mmBERT: Unified Cross-Verification & Boundary-Aware Span Detector.

Combines in ONE single-pass multilingual encoder (jhu-clsp/mmBERT-base, ~307M + ~3% params):
1. Cross-Verification Block (Answer -> Context+Question Full Multi-Head Cross-Attention
   with LayerScale + Asymmetric Fact-Comparison [h; e; |h-e|; h*e; a_max; H_ctx]).
2. Word-Aware Subword Residual Adapter (groups subwords by whitespace/Unicode word boundary
   via offset_mapping to mitigate Gemma-2 missing prefix space & morphology fragmentation).
3. Bounded-Width Biaffine Span-Token Head (0 <= j - i < L_max, fused smoothly with token probs).
4. Response Gate (LogSumExp smooth-max over token logits + mean-pooled answer state).

All components are individually toggleable via CrossSpanConfig for clean A0 -> A4 ablations.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from src.span_detection.losses import (
    BoundedBiaffineSpanFocalLoss,
    CounterfactualContextSwapLoss,
    DifferentiableSoftIoULoss,
    FocalBCEWithLogitsLoss,
    IntraWordConsistencyLoss,
    ResponseGateBCELoss,
)


@dataclass
class CrossSpanConfig:
    backbone_name: str = "jhu-clsp/mmBERT-base"
    use_focal_bce: bool = False
    focal_gamma: float = 2.0
    use_soft_iou: bool = False
    soft_iou_weight: float = 0.5
    use_cross_verify: bool = False
    cv_dim: int | None = None
    cv_num_heads: int = 8
    cv_dropout: float = 0.1
    cv_layerscale_init: float = 0.01
    use_word_adapter: bool = False
    word_adapter_dropout: float = 0.1
    word_pre_ln: bool = False
    word_layerscale_init: float = 0.01
    use_biaffine: bool = False
    biaffine_dim: int = 192
    biaffine_max_width: int = 32
    biaffine_weight: float = 0.5
    biaffine_focal_gamma: float = 2.0
    biaffine_bias_init: float = -5.0
    biaffine_fuse_lambda: float = 0.6
    biaffine_fusion_mode: str = "linear_prob"
    fuse_alpha_init: float = 0.0
    fuse_alpha_lr_mult: float = 1.0
    use_response_gate: bool = False
    response_gate_weight: float = 0.25
    response_lse_tau: float = 2.0
    resp_lse_length_norm: bool = False
    detach_resp_lse: bool = False
    use_cf_loss: bool = False
    cf_weight: float = 0.2
    cf_margin: float = 0.4
    word_cons_weight: float = 0.0
    msd_samples: int = 1
    use_layer_mix: bool = False
    head_dropout: float = 0.1
    max_answer_len: int = 512

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CrossVerificationBlock(nn.Module):
    """Single-layer Answer -> Context+Question Full Multi-Head Cross-Attention + Fact-Comp.

    Breaks the 128-token local sliding window blind spot present in 15/22 layers of mmBERT-base
    and separates Conflict (high a_max, large |h - e|) from Baseless (low a_max, high H_ctx).
    Supports optional low-rank bottleneck `cv_dim < hidden_size` to reduce overfitting.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        layerscale_init: float = 0.01,
        cv_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        proj_dim = int(cv_dim) if (cv_dim is not None and int(cv_dim) > 0) else hidden_size
        assert proj_dim % num_heads == 0, "proj_dim must be divisible by num_heads"
        self.proj_dim = proj_dim
        self.num_heads = num_heads
        self.head_dim = proj_dim // num_heads

        self.q_proj = nn.Linear(hidden_size, proj_dim)
        self.k_proj = nn.Linear(hidden_size, proj_dim)
        self.v_proj = nn.Linear(hidden_size, proj_dim)
        self.o_proj = nn.Linear(proj_dim, proj_dim)
        self.attn_drop = nn.Dropout(dropout)

        if proj_dim < hidden_size:
            self.h_down = nn.Linear(hidden_size, proj_dim)
            self.comp_fc = nn.Linear(4 * proj_dim + 2, proj_dim)
            self.comp_ln = nn.LayerNorm(proj_dim)
            self.up_proj = nn.Linear(proj_dim, hidden_size)
        else:
            self.h_down = None
            self.comp_fc = nn.Linear(4 * hidden_size + 2, hidden_size)
            self.comp_ln = nn.LayerNorm(hidden_size)
            self.up_proj = None

        self.comp_drop = nn.Dropout(dropout)
        self.layer_scale = nn.Parameter(torch.full((hidden_size,), float(layerscale_init)))

    def forward(
        self,
        h_ans: torch.Tensor,
        h_ctx: torch.Tensor,
        ctx_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (h_ans_verified, a_max, h_ctx_entropy)."""
        bsz, t_a, _ = h_ans.shape
        t_c = h_ctx.shape[1]

        q = self.q_proj(h_ans).view(bsz, t_a, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_ctx).view(bsz, t_c, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_ctx).view(bsz, t_c, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Mask out padded/non-context positions; ensure at least 1 position stays finite per row
        cm = ctx_mask.bool()
        empty_ctx = ~cm.any(dim=-1, keepdim=True)
        safe_cm = cm.clone()
        if empty_ctx.any():
            safe_cm[:, 0] = safe_cm[:, 0] | empty_ctx.squeeze(-1)
        scores = scores.masked_fill(~safe_cm[:, None, None, :], -1e4)

        attn = torch.softmax(scores, dim=-1)  # (B, H, T_A, T_C) in fp32 for stable entropy
        attn_drop = self.attn_drop(attn).to(v.dtype)
        e_ans = torch.matmul(attn_drop, v).transpose(1, 2).contiguous().view(bsz, t_a, self.proj_dim)
        e_ans = self.o_proj(e_ans)

        # Differentiable grounding signals from head-averaged attention
        attn_mean = attn.mean(dim=1)  # (B, T_A, T_C)
        a_max = attn_mean.max(dim=-1, keepdim=True).values  # (B, T_A, 1)
        valid_lens = safe_cm.float().sum(dim=-1, keepdim=True).clamp(min=2.0)
        ent = -(attn_mean * torch.log(attn_mean.clamp(min=1e-8))).sum(dim=-1, keepdim=True)
        h_ent = ent / torch.log(valid_lens[:, None, :])  # normalized to [0, 1]

        h_cmp = self.h_down(h_ans) if self.h_down is not None else h_ans
        comp_in = torch.cat(
            [
                h_cmp,
                e_ans,
                (h_cmp - e_ans).abs(),
                h_cmp * e_ans,
                a_max.to(h_ans.dtype),
                h_ent.to(h_ans.dtype),
            ],
            dim=-1,
        )
        delta = self.comp_drop(F.gelu(self.comp_ln(self.comp_fc(comp_in))))
        if self.up_proj is not None:
            delta = self.up_proj(delta)
        h_out = h_ans + self.layer_scale.to(h_ans.dtype) * delta
        return h_out, a_max.squeeze(-1), h_ent.squeeze(-1)


class WordAwareResidualAdapter(nn.Module):
    """Groups subword tokens belonging to the same word via intra-word attention pooling."""

    def __init__(
        self,
        hidden_size: int,
        dropout: float = 0.1,
        pre_ln: bool = False,
        layerscale_init: float = 0.01,
    ) -> None:
        super().__init__()
        self.pre_ln = bool(pre_ln)
        self.att_w = nn.Linear(hidden_size, hidden_size // 2)
        self.att_v = nn.Linear(hidden_size // 2, 1, bias=False)
        self.gate = nn.Linear(2 * hidden_size, hidden_size)
        self.proj = nn.Linear(2 * hidden_size, hidden_size)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden_size)
        if self.pre_ln:
            self.layer_scale = nn.Parameter(torch.full((hidden_size,), float(layerscale_init)))
        else:
            self.layer_scale = None

    def forward(self, h_ans: torch.Tensor, word_group_ids: torch.Tensor) -> torch.Tensor:
        """word_group_ids: (B, T_A), non-negative int per word, -1 for pad/ignored."""
        bsz, t_a, d = h_ans.shape
        h_in = self.ln(h_ans) if self.pre_ln else h_ans

        # Intra-word pairwise mask: (B, T_A, T_A) — safe for T_A <= 512 (~1-2MB)
        valid = word_group_ids >= 0
        same_word = (
            (word_group_ids[:, :, None] == word_group_ids[:, None, :])
            & valid[:, :, None]
            & valid[:, None, :]
        )
        # Ensure diagonal is valid for isolated/padded positions to avoid NaN softmax
        eye = torch.eye(t_a, device=h_ans.device, dtype=torch.bool).unsqueeze(0)
        safe_same = same_word | eye

        raw_score = self.att_v(torch.tanh(self.att_w(h_in))).squeeze(-1)  # (B, T_A)
        scores = raw_score[:, None, :].expand(bsz, t_a, t_a).float()
        scores = scores.masked_fill(~safe_same, -1e4)
        weights = torch.softmax(scores, dim=-1).to(h_in.dtype)
        u_word = torch.bmm(weights, h_in)

        cat = torch.cat([h_in, u_word], dim=-1)
        g = torch.sigmoid(self.gate(cat))
        upd = self.drop(self.proj(cat))
        if self.pre_ln and self.layer_scale is not None:
            return h_ans + self.layer_scale.to(h_ans.dtype) * (g * upd)
        return self.ln(h_ans + g * upd)


class BoundedBiaffineHead(nn.Module):
    """Scores bounded-width answer spans (0 <= j - i < max_width) with negative bias init."""

    def __init__(
        self,
        hidden_size: int,
        span_dim: int = 192,
        max_width: int = 32,
        bias_init: float = -5.0,
    ) -> None:
        super().__init__()
        self.span_dim = span_dim
        self.max_width = max_width

        self.start_fc = nn.Linear(hidden_size, span_dim)
        self.end_fc = nn.Linear(hidden_size, span_dim)
        self.u_mat = nn.Parameter(torch.empty(span_dim, span_dim))
        nn.init.xavier_uniform_(self.u_mat)
        self.v_start = nn.Linear(span_dim, 1, bias=False)
        self.v_end = nn.Linear(span_dim, 1, bias=False)
        self.width_emb = nn.Embedding(max_width, 1)
        nn.init.zeros_(self.width_emb.weight)
        self.bias = nn.Parameter(torch.tensor(float(bias_init)))

    def forward(self, h_ans: torch.Tensor, ans_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (span_logits, span_mask) of shape (B, T_A, max_width)."""
        bsz, t_a, _ = h_ans.shape
        w = min(self.max_width, t_a)
        qs = F.gelu(self.start_fc(h_ans))  # (B, T_A, Ds)
        qe = F.gelu(self.end_fc(h_ans))    # (B, T_A, Ds)

        # Pad end representation on the right so offset j = i + k is vectorized
        qe_pad = F.pad(qe, (0, 0, 0, w - 1))  # (B, T_A + w - 1, Ds)
        mask_pad = F.pad(ans_mask.bool(), (0, w - 1), value=False)

        # Gather (B, T_A, w, Ds)
        idx = torch.arange(w, device=h_ans.device)[None, :] + torch.arange(t_a, device=h_ans.device)[:, None]
        qe_win = qe_pad[:, idx, :]  # (B, T_A, w, Ds)
        end_valid = mask_pad[:, idx]  # (B, T_A, w)
        span_mask = ans_mask.bool()[:, :, None] & end_valid

        qs_u = torch.matmul(qs, self.u_mat)  # (B, T_A, Ds)
        bi_term = torch.einsum("bid,biwd->biw", qs_u, qe_win)
        s_term = self.v_start(qs)  # (B, T_A, 1)
        e_term = self.v_end(qe_win).squeeze(-1)  # (B, T_A, w)
        w_term = self.width_emb.weight[:w, 0].view(1, 1, w)

        logits = bi_term + s_term + e_term + w_term + self.bias
        if w < self.max_width:
            logits = F.pad(logits, (0, self.max_width - w), value=-20.0)
            span_mask = F.pad(span_mask, (0, self.max_width - w), value=False)
        return logits, span_mask

    @staticmethod
    def max_pool_to_tokens(span_logits: torch.Tensor, span_mask: torch.Tensor) -> torch.Tensor:
        """Convert (B, T_A, W) span probabilities into per-token max covering span prob (B, T_A)."""
        bsz, t_a, max_w = span_logits.shape
        probs = torch.sigmoid(span_logits.float()) * span_mask.float()
        tok_max = torch.zeros(bsz, t_a, device=span_logits.device, dtype=torch.float32)
        w = min(max_w, t_a)
        for k in range(w):
            # Span starting at i with length k+1 covers tokens i .. i+k
            # Equivalently token t is covered by starts i in [t-k, t]
            p_k = probs[:, : t_a - k, k]  # (B, T_A - k)
            if k == 0:
                pooled = p_k
            else:
                padded = F.pad(p_k, (k, k), value=0.0)  # (B, T_A + k)
                pooled = F.max_pool1d(padded.unsqueeze(1), kernel_size=k + 1, stride=1).squeeze(1)
            tok_max = torch.maximum(tok_max, pooled)
        return tok_max

    @staticmethod
    def max_pool_logits_to_tokens(span_logits: torch.Tensor, span_mask: torch.Tensor) -> torch.Tensor:
        """Convert (B, T_A, W) span logits into per-token max covering span logit (B, T_A)."""
        bsz, t_a, max_w = span_logits.shape
        masked = span_logits.float().masked_fill(~span_mask.bool(), -20.0)
        tok_max = torch.full((bsz, t_a), -20.0, device=span_logits.device, dtype=torch.float32)
        w = min(max_w, t_a)
        for k in range(w):
            l_k = masked[:, : t_a - k, k]
            if k == 0:
                pooled = l_k
            else:
                padded = F.pad(l_k, (k, k), value=-20.0)
                pooled = F.max_pool1d(padded.unsqueeze(1), kernel_size=k + 1, stride=1).squeeze(1)
            tok_max = torch.maximum(tok_max, pooled)
        return tok_max


class CrossSpanMMBERT(nn.Module):
    """Single-module encoder unifying Cross-Verification, Word-Aware Adapter, Biaffine & Gate."""

    def __init__(self, cfg: CrossSpanConfig, dummy_backbone_config: Any | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        if dummy_backbone_config is not None:
            self.backbone = AutoModel.from_config(dummy_backbone_config)
        else:
            self.backbone = AutoModel.from_pretrained(
                cfg.backbone_name,
                attn_implementation="sdpa",
            )
        hidden_size = int(self.backbone.config.hidden_size)
        self.hidden_size = hidden_size

        # Role embeddings: 0=context, 1=question, 2=answer, 3=other/pad
        self.use_role_emb = bool(cfg.use_cross_verify)
        if self.use_role_emb:
            self.role_emb = nn.Embedding(4, hidden_size)
            nn.init.normal_(self.role_emb.weight, std=0.01)

        self.cross_verify = (
            CrossVerificationBlock(
                hidden_size=hidden_size,
                num_heads=cfg.cv_num_heads,
                dropout=cfg.cv_dropout,
                layerscale_init=cfg.cv_layerscale_init,
                cv_dim=cfg.cv_dim,
            )
            if cfg.use_cross_verify
            else None
        )
        self.word_adapter = (
            WordAwareResidualAdapter(
                hidden_size=hidden_size,
                dropout=cfg.word_adapter_dropout,
                pre_ln=cfg.word_pre_ln,
                layerscale_init=cfg.word_layerscale_init,
            )
            if cfg.use_word_adapter
            else None
        )
        self.biaffine = (
            BoundedBiaffineHead(
                hidden_size=hidden_size,
                span_dim=cfg.biaffine_dim,
                max_width=cfg.biaffine_max_width,
                bias_init=cfg.biaffine_bias_init,
            )
            if cfg.use_biaffine
            else None
        )

        # Adaptive residual / logit fusion gate
        self.use_adaptive_fusion = bool(
            cfg.use_biaffine and cfg.biaffine_fusion_mode in ("adaptive_residual", "adaptive_logit")
        )
        if self.use_adaptive_fusion:
            self.fuse_gate = nn.Linear(hidden_size, 1)
            self.fuse_alpha = nn.Parameter(torch.tensor(float(cfg.fuse_alpha_init)))
            self.fuse_span_offset = nn.Parameter(torch.tensor(float(cfg.biaffine_bias_init)))
        else:
            self.fuse_gate = None
            self.fuse_alpha = None
            self.fuse_span_offset = None

        self.head_drop = nn.Dropout(cfg.head_dropout)
        self.token_head = nn.Linear(hidden_size, 1)

        self.resp_proj = nn.Linear(hidden_size, 1) if cfg.use_response_gate else None

        # Losses
        self.tok_loss_fn = FocalBCEWithLogitsLoss(
            gamma=cfg.focal_gamma if cfg.use_focal_bce else 0.0
        )
        self.iou_loss_fn = DifferentiableSoftIoULoss(eps=1.0, mode="batch_micro") if cfg.use_soft_iou else None
        self.biaffine_loss_fn = BoundedBiaffineSpanFocalLoss(gamma=cfg.biaffine_focal_gamma) if cfg.use_biaffine else None
        self.resp_loss_fn = ResponseGateBCELoss() if cfg.use_response_gate else None
        self.cf_loss_fn = CounterfactualContextSwapLoss(margin=cfg.cf_margin) if cfg.use_cf_loss else None
        self.word_cons_loss_fn = IntraWordConsistencyLoss() if cfg.word_cons_weight > 0.0 else None
        self.layer_mix_logits = (
            nn.Parameter(torch.tensor([-2.0, -1.0, 2.0])) if cfg.use_layer_mix else None
        )

    def enable_gradient_checkpointing(self) -> None:
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        backbone = sum(p.numel() for p in self.backbone.parameters())
        return {
            "total": total,
            "backbone": backbone,
            "added": total - backbone,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        role_ids: torch.Tensor,
        ans_gather_idx: torch.Tensor,
        ans_gather_mask: torch.Tensor,
        ctx_gather_mask: torch.Tensor | None = None,
        word_group_ids: torch.Tensor | None = None,
        token_labels: torch.Tensor | None = None,
        span_labels: torch.Tensor | None = None,
        resp_labels: torch.Tensor | None = None,
        biaffine_warmup_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Forward pass operating on packed [CLS] C [SEP] Q [SEP] A [SEP] sequences.

        ans_gather_idx: (B, T_A) positions of answer tokens in input_ids.
        ans_gather_mask: (B, T_A) boolean mask of valid answer tokens.
        """
        if self.use_role_emb:
            inputs_embeds = self.backbone.embeddings(input_ids=input_ids)
            r_ids = role_ids.clamp(0, 3)
            inputs_embeds = inputs_embeds + self.role_emb(r_ids).to(inputs_embeds.dtype)
            out = self.backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                output_hidden_states=self.cfg.use_layer_mix,
            )
        else:
            out = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=self.cfg.use_layer_mix,
            )

        layer_mix_weights = None
        if self.layer_mix_logits is not None and getattr(out, "hidden_states", None) is not None:
            hs = out.hidden_states
            n_hs = len(hs)
            idx = [max(1, n_hs - 7), max(1, n_hs - 4), n_hs - 1]
            norm_fn = getattr(self.backbone, "final_norm", None)
            w = torch.softmax(self.layer_mix_logits.float(), dim=0).to(out.last_hidden_state.dtype)
            normed = []
            for k, layer_i in enumerate(idx):
                if k == len(idx) - 1:
                    normed.append(out.last_hidden_state)
                elif norm_fn is not None:
                    normed.append(norm_fn(hs[layer_i]))
                else:
                    normed.append(F.layer_norm(hs[layer_i], (hs[layer_i].shape[-1],)))
            seq_h = w[0] * normed[0] + w[1] * normed[1] + w[2] * normed[2]
            layer_mix_weights = w.detach().float()
        else:
            seq_h = out.last_hidden_state  # (B, L, d)
        bsz, _, d = seq_h.shape
        t_a = ans_gather_idx.shape[1]

        # Gather answer token states (B, T_A, d)
        gather_exp = ans_gather_idx.unsqueeze(-1).expand(bsz, t_a, d)
        h_ans_raw = torch.gather(seq_h, dim=1, index=gather_exp)
        h_ans = h_ans_raw

        if ctx_gather_mask is None and (self.cross_verify is not None):
            ctx_gather_mask = ((role_ids == 0) | (role_ids == 1)) & attention_mask.bool()

        if self.cross_verify is not None:
            h_ans, _, _ = self.cross_verify(h_ans, seq_h, ctx_gather_mask)

        if self.word_adapter is not None and word_group_ids is not None:
            h_ans = self.word_adapter(h_ans, word_group_ids)

        h_drop = self.head_drop(h_ans)
        if self.training and self.cfg.msd_samples > 1:
            tok_logits = torch.stack(
                [self.token_head(self.head_drop(h_ans)).squeeze(-1) for _ in range(self.cfg.msd_samples)],
                dim=0,
            ).mean(dim=0)
        else:
            tok_logits = self.token_head(h_drop).squeeze(-1)  # (B, T_A)
        tok_probs = torch.sigmoid(tok_logits.detach().float())

        result: dict[str, torch.Tensor] = {
            "tok_logits": tok_logits,
            "tok_probs": tok_probs,
            "fused_probs": tok_probs,
        }
        if layer_mix_weights is not None:
            result["layer_mix_weights"] = layer_mix_weights

        span_logits = None
        span_mask = None
        fused_logits = None
        if self.biaffine is not None:
            span_logits, span_mask = self.biaffine(h_drop, ans_gather_mask)
            result["span_logits"] = span_logits
            result["span_mask"] = span_mask
            if (
                self.cfg.biaffine_fusion_mode == "adaptive_logit"
                and self.fuse_gate is not None
                and self.fuse_alpha is not None
                and self.fuse_span_offset is not None
            ):
                with torch.no_grad():
                    span_tok_logits = BoundedBiaffineHead.max_pool_logits_to_tokens(span_logits.detach(), span_mask)
                g_t = torch.sigmoid(self.fuse_gate(h_drop).squeeze(-1).float())
                span_delta = torch.tanh((span_tok_logits - self.fuse_span_offset.float()) / 3.0) * 3.0
                warmup_scale = float(biaffine_warmup_scale) if self.training else 1.0
                alpha_eff = torch.tanh(self.fuse_alpha.float())
                fused_logits = tok_logits.float() + warmup_scale * alpha_eff * g_t * span_delta
                result["fused_logits"] = fused_logits
                result["fused_probs"] = torch.sigmoid(fused_logits.detach())
                result["fuse_alpha"] = alpha_eff.detach().float()
            elif (
                self.use_adaptive_fusion
                and self.fuse_gate is not None
                and self.fuse_alpha is not None
                and self.fuse_span_offset is not None
            ):
                with torch.no_grad():
                    span_tok_probs = BoundedBiaffineHead.max_pool_to_tokens(span_logits.detach(), span_mask)
                g_t = torch.sigmoid(self.fuse_gate(h_drop).squeeze(-1).float())
                span_prior = torch.sigmoid(self.fuse_span_offset.float())
                fused_logits = tok_logits.float() + self.fuse_alpha.float() * g_t * (span_tok_probs - span_prior)
                result["fused_logits"] = fused_logits
                result["fused_probs"] = torch.sigmoid(fused_logits.detach())
                result["fuse_alpha"] = self.fuse_alpha.detach().float()
            else:
                with torch.no_grad():
                    span_tok_probs = BoundedBiaffineHead.max_pool_to_tokens(span_logits.detach(), span_mask)
                lam = float(self.cfg.biaffine_fuse_lambda)
                result["fused_probs"] = lam * tok_probs + (1.0 - lam) * span_tok_probs

        resp_logits = None
        if self.resp_proj is not None:
            tau = float(self.cfg.response_lse_tau)
            z_for_lse = tok_logits.detach().float() if self.cfg.detach_resp_lse else tok_logits.float()
            masked_z = z_for_lse.masked_fill(~ans_gather_mask.bool(), -1e4)
            lse_pool = torch.logsumexp(tau * masked_z, dim=-1) / tau
            if self.cfg.resp_lse_length_norm:
                valid_lens = ans_gather_mask.float().sum(dim=-1).clamp(min=1.0)
                lse_pool = lse_pool - torch.log(valid_lens) / tau
            am = ans_gather_mask.float().unsqueeze(-1)
            h_mean = (h_ans * am).sum(dim=1) / am.sum(dim=1).clamp(min=1.0)
            resp_logits = lse_pool + self.resp_proj(h_mean).squeeze(-1).float()
            result["resp_logits"] = resp_logits
            result["resp_probs"] = torch.sigmoid(resp_logits.detach())

        if token_labels is not None:
            if fused_logits is not None:
                l_tok_raw = self.tok_loss_fn(tok_logits, token_labels, ans_gather_mask)
                l_tok_fused = self.tok_loss_fn(fused_logits, token_labels, ans_gather_mask)
                loss = 0.5 * l_tok_raw + 0.5 * l_tok_fused
                loss_parts: dict[str, torch.Tensor] = {"tok": loss.detach()}
                if self.iou_loss_fn is not None:
                    l_iou_raw = self.iou_loss_fn(tok_logits, token_labels, ans_gather_mask)
                    l_iou_fused = self.iou_loss_fn(fused_logits, token_labels, ans_gather_mask)
                    l_iou = 0.5 * l_iou_raw + 0.5 * l_iou_fused
                    loss = loss + self.cfg.soft_iou_weight * l_iou
                    loss_parts["iou"] = l_iou.detach()
            else:
                loss = self.tok_loss_fn(tok_logits, token_labels, ans_gather_mask)
                loss_parts = {"tok": loss.detach()}
                if self.iou_loss_fn is not None:
                    l_iou = self.iou_loss_fn(tok_logits, token_labels, ans_gather_mask)
                    loss = loss + self.cfg.soft_iou_weight * l_iou
                    loss_parts["iou"] = l_iou.detach()

            if (
                self.biaffine_loss_fn is not None
                and span_logits is not None
                and span_labels is not None
                and span_mask is not None
                and biaffine_warmup_scale > 0.0
            ):
                l_bi = self.biaffine_loss_fn(span_logits, span_labels, span_mask)
                loss = loss + (self.cfg.biaffine_weight * biaffine_warmup_scale) * l_bi
                loss_parts["biaffine"] = l_bi.detach()

            if self.resp_loss_fn is not None and resp_logits is not None and resp_labels is not None:
                l_resp = self.resp_loss_fn(resp_logits, resp_labels)
                loss = loss + self.cfg.response_gate_weight * l_resp
                loss_parts["resp"] = l_resp.detach()

            # Counterfactual Context-Swap Loss: ZERO extra backbone forward pass!
            if (
                self.cf_loss_fn is not None
                and self.cross_verify is not None
                and ctx_gather_mask is not None
                and bsz >= 2
            ):
                seq_h_swap = torch.roll(seq_h.detach(), shifts=1, dims=0)
                ctx_mask_swap = torch.roll(ctx_gather_mask, shifts=1, dims=0)
                h_cf, _, _ = self.cross_verify(h_ans_raw, seq_h_swap, ctx_mask_swap)
                if self.word_adapter is not None and word_group_ids is not None:
                    h_cf = self.word_adapter(h_cf, word_group_ids)
                cf_logits = self.token_head(self.head_drop(h_cf)).squeeze(-1)
                l_cf = self.cf_loss_fn(tok_logits, cf_logits, token_labels, ans_gather_mask)
                loss = loss + self.cfg.cf_weight * l_cf
                loss_parts["cf"] = l_cf.detach()

            if self.word_cons_loss_fn is not None and word_group_ids is not None:
                wc_logits = fused_logits if fused_logits is not None else tok_logits
                l_wc = self.word_cons_loss_fn(wc_logits, word_group_ids, ans_gather_mask)
                loss = loss + self.cfg.word_cons_weight * l_wc
                loss_parts["word_cons"] = l_wc.detach()

            result["loss"] = loss
            result["loss_parts"] = loss_parts

        return result
