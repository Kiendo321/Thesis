"""Metric-aligned losses for CrossSpan-mmBERT (Focal BCE, Soft-IoU, Biaffine Focal, Response Gate)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalBCEWithLogitsLoss(nn.Module):
    """Binary focal loss computed strictly over masked answer tokens."""

    def __init__(self, gamma: float = 2.0, alpha: float | None = None) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.alpha = alpha

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        valid = mask.bool()
        if not valid.any():
            return logits.sum() * 0.0
        z = logits[valid].float()
        y = targets[valid].float()
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        if self.gamma <= 0.0 and self.alpha is None:
            return bce.mean()
        p = torch.sigmoid(z)
        pt = p * y + (1.0 - p) * (1.0 - y)
        focal = (1.0 - pt).clamp(min=1e-6).pow(self.gamma)
        if self.alpha is not None:
            alpha_t = self.alpha * y + (1.0 - self.alpha) * (1.0 - y)
            focal = focal * alpha_t
        return (focal * bce).mean()


class DifferentiableSoftIoULoss(nn.Module):
    """Differentiable Soft-IoU (Jaccard) loss over answer tokens.

    Supports two modes:
    - `batch_micro` (default): Computes micro Soft-IoU across all valid answer tokens in
      the mini-batch (returns 0.0 if the entire batch is clean, letting calibrated BCE
      handle clean samples without imposing a singular `1/(1+fp_mass)` wall on sparse
      tasks like RAGTruth Summary).
    - `per_sample`: Legacy per-sample formulation with explicit clean-sample penalty.
    """

    def __init__(self, eps: float = 1.0, mode: str = "batch_micro") -> None:
        super().__init__()
        if mode not in ("batch_micro", "per_sample"):
            raise ValueError(f"Unsupported Soft-IoU mode: {mode}")
        self.eps = float(eps)
        self.mode = mode

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        y = targets.float()
        m = mask.float()

        p_m = probs * m
        y_m = y * m

        if self.mode == "batch_micro":
            gold_sum = y_m.sum()
            if gold_sum.item() <= 0.0:
                return logits.sum() * 0.0
            inter = (p_m * y_m).sum()
            union = (p_m + y_m - p_m * y_m).sum()
            return 1.0 - (inter + self.eps) / (union + self.eps)

        # Legacy per-sample soft Jaccard
        inter_pos = (p_m * y_m).sum(dim=-1)
        union_pos = (p_m + y_m - p_m * y_m).sum(dim=-1)
        iou_pos = (inter_pos + self.eps) / (union_pos + self.eps)

        has_pos = (y_m.sum(dim=-1) > 0).float()
        fp_mass = p_m.sum(dim=-1)
        iou_clean = self.eps / (fp_mass + self.eps)

        soft_iou = has_pos * iou_pos + (1.0 - has_pos) * iou_clean
        return (1.0 - soft_iou).mean()


class BoundedBiaffineSpanFocalLoss(nn.Module):
    """Focal BCE loss over valid bounded-width answer span pairs (0 <= j - i < L_max)."""

    def __init__(self, gamma: float = 2.0, pos_weight_cap: float = 1.0) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.pos_weight_cap = float(pos_weight_cap)

    def forward(
        self,
        span_logits: torch.Tensor,
        span_targets: torch.Tensor,
        span_mask: torch.Tensor,
    ) -> torch.Tensor:
        valid = span_mask.bool()
        if not valid.any():
            return span_logits.sum() * 0.0
        z = span_logits[valid].float()
        y = span_targets[valid].float()
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
        p = torch.sigmoid(z)
        pt = p * y + (1.0 - p) * (1.0 - y)
        focal = (1.0 - pt).clamp(min=1e-6).pow(self.gamma)
        if self.pos_weight_cap > 1.0:
            w = torch.where(y > 0.5, self.pos_weight_cap, 1.0)
            return (w * focal * bce).mean()
        return (focal * bce).mean()


class ResponseGateBCELoss(nn.Module):
    """Binary cross-entropy loss on the response-level hallucination gate."""

    def forward(self, resp_logits: torch.Tensor, resp_targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            resp_logits.float(), resp_targets.float()
        )


class CounterfactualContextSwapLoss(nn.Module):
    """Margin ranking loss pushing swapped-context hallucination probability above grounded prob."""

    def __init__(self, margin: float = 0.4) -> None:
        super().__init__()
        self.margin = float(margin)

    def forward(
        self,
        orig_logits: torch.Tensor,
        cf_logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        sup_mask = mask.bool() & (targets < 0.5)
        if not sup_mask.any():
            return cf_logits.sum() * 0.0
        p_orig = torch.sigmoid(orig_logits[sup_mask].detach().float())
        p_cf = torch.sigmoid(cf_logits[sup_mask].float())
        return F.relu(self.margin - (p_cf - p_orig)).mean()


class IntraWordConsistencyLoss(nn.Module):
    """Zero-parameter intra-word probability consistency loss (reduces subword fragmentation).

    Minimizes MSE between each subword probability and its word-group mean probability
    strictly for words split into >=2 valid answer subword tokens.
    """

    def forward(
        self,
        logits: torch.Tensor,
        word_group_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        valid = mask.bool() & (word_group_ids >= 0)
        same_word = (
            (word_group_ids[:, :, None] == word_group_ids[:, None, :])
            & valid[:, :, None]
            & valid[:, None, :]
        )
        counts = same_word.float().sum(dim=-1)  # (B, T_A)
        multi = valid & (counts > 1.0)
        if not multi.any():
            return logits.sum() * 0.0
        p_bar = (same_word.float() * probs[:, None, :]).sum(dim=-1) / counts.clamp(min=1.0)
        return ((probs - p_bar) ** 2)[multi].mean()
