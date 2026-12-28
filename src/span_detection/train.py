"""Training & evaluation CLI for CrossSpan-mmBERT (supports RTX 5060 8GB pilot & Colab L4 full)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.span_detection.data import SpanDetectionDataset, load_dataset_split, make_collate_fn
from src.span_detection.metrics import (
    compute_psiloqa_metrics,
    compute_ragtruth_metrics,
    project_token_probs_to_char_probs,
    tune_global_threshold,
)
from src.span_detection.model import CrossSpanConfig, CrossSpanMMBERT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer_param_groups(
    model: CrossSpanMMBERT,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
    layer_lr_decay: float = 1.0,
    fuse_alpha_lr_mult: float = 1.0,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with optional layer-wise LR decay (LLRD) and gate LR multiplier."""
    no_decay = (
        "bias",
        "LayerNorm.weight",
        "LayerNorm.bias",
        "norm.weight",
        "layer_scale",
        "fuse_alpha",
        "fuse_span_offset",
        "layer_mix_logits",
    )

    def _wd(name: str) -> float:
        return 0.0 if any(nd in name for nd in no_decay) else weight_decay

    head_decay: list[torch.nn.Parameter] = []
    head_nodecay: list[torch.nn.Parameter] = []
    fuse_gate_params: list[torch.nn.Parameter] = []
    backbone_named: list[tuple[str, torch.nn.Parameter]] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_named.append((name, param))
        elif fuse_alpha_lr_mult != 1.0 and name in ("fuse_alpha", "fuse_span_offset"):
            fuse_gate_params.append(param)
        else:
            if _wd(name) == 0.0:
                head_nodecay.append(param)
            else:
                head_decay.append(param)

    groups: list[dict[str, Any]] = []
    if head_decay:
        groups.append({"params": head_decay, "lr": lr_head, "weight_decay": weight_decay})
    if head_nodecay:
        groups.append({"params": head_nodecay, "lr": lr_head, "weight_decay": 0.0})
    if fuse_gate_params:
        groups.append({"params": fuse_gate_params, "lr": lr_head * fuse_alpha_lr_mult, "weight_decay": 0.0})

    if layer_lr_decay >= 1.0 or not backbone_named:
        bb_decay = [p for n, p in backbone_named if _wd(n) > 0.0]
        bb_nodecay = [p for n, p in backbone_named if _wd(n) == 0.0]
        if bb_decay:
            groups.append({"params": bb_decay, "lr": lr_backbone, "weight_decay": weight_decay})
        if bb_nodecay:
            groups.append({"params": bb_nodecay, "lr": lr_backbone, "weight_decay": 0.0})
        return groups

    # Detect number of transformer layers in ModernBERT (`backbone.layers.<idx>.*`) or BERT (`encoder.layer.<idx>.*`)
    layer_indices: list[int] = []
    for name, _ in backbone_named:
        parts = name.split(".")
        for marker in ("layers", "layer"):
            if marker in parts:
                pos = parts.index(marker)
                if pos + 1 < len(parts) and parts[pos + 1].isdigit():
                    layer_indices.append(int(parts[pos + 1]))
    num_layers = (max(layer_indices) + 1) if layer_indices else 0

    buckets: dict[tuple[float, float], list[torch.nn.Parameter]] = {}
    for name, param in backbone_named:
        parts = name.split(".")
        layer_id: int | None = None
        for marker in ("layers", "layer"):
            if marker in parts:
                pos = parts.index(marker)
                if pos + 1 < len(parts) and parts[pos + 1].isdigit():
                    layer_id = int(parts[pos + 1])
                    break
        if "embeddings" in parts:
            scale = layer_lr_decay ** (num_layers + 1)
        elif layer_id is not None:
            scale = layer_lr_decay ** (num_layers - layer_id)
        else:
            scale = 1.0
        key = (round(lr_backbone * scale, 12), _wd(name))
        buckets.setdefault(key, []).append(param)

    for (lr_val, wd_val), params in sorted(buckets.items()):
        groups.append({"params": params, "lr": lr_val, "weight_decay": wd_val})
    return groups


def _primary_score(val_metrics: dict[str, Any], dataset_name: str) -> float:
    key = "mean_iou" if dataset_name == "psiloqa" else "span_f1"
    return float(val_metrics["tuned_dev"][key])


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


@torch.no_grad()
def evaluate(
    model: CrossSpanMMBERT,
    loader: DataLoader,
    raw_records: list[dict[str, Any]],
    dataset_name: str,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    return_preds: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    model.eval()
    fused_records: list[dict[str, Any]] = []
    tok_records: list[dict[str, Any]] = []
    saved_preds: list[dict[str, Any]] = []
    last_fuse_alpha: float | None = None
    disable_tqdm = os.environ.get("TQDM_DISABLE") == "1"

    for batch in tqdm(loader, desc=f"Eval {dataset_name}", leave=False, disable=disable_tqdm):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        role_ids = batch["role_ids"].to(device, non_blocking=True)
        ans_gather_idx = batch["ans_gather_idx"].to(device, non_blocking=True)
        ans_gather_mask = batch["ans_gather_mask"].to(device, non_blocking=True)
        word_group_ids = batch["word_group_ids"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                role_ids=role_ids,
                ans_gather_idx=ans_gather_idx,
                ans_gather_mask=ans_gather_mask,
                word_group_ids=word_group_ids,
            )
        fused_probs = out["fused_probs"].float().cpu().numpy()
        tok_probs = out["tok_probs"].float().cpu().numpy()
        resp_probs = out["resp_probs"].float().cpu().numpy() if "resp_probs" in out else None
        if "fuse_alpha" in out:
            last_fuse_alpha = float(out["fuse_alpha"].item())
        ans_mask_np = batch["ans_gather_mask"].numpy()

        for b_i, rec_idx in enumerate(batch["indices"]):
            rec = raw_records[rec_idx]
            valid_len = int(ans_mask_np[b_i].sum())
            offsets = batch["offsets_list"][b_i][:valid_len]
            p_fused = fused_probs[b_i, :valid_len]
            p_tok = tok_probs[b_i, :valid_len]
            char_fused = project_token_probs_to_char_probs(p_fused, offsets, rec["answer_len"])
            char_tok = project_token_probs_to_char_probs(p_tok, offsets, rec["answer_len"])
            resp_val = float(resp_probs[b_i]) if resp_probs is not None else None
            base_entry = {
                "id": rec["id"],
                "lang": rec["lang"],
                "task_type": rec["task_type"],
                "answer_len": rec["answer_len"],
                "context_len": rec["context_len"],
                "answer_text": rec["answer"],
                "gold_spans": rec["gold_spans"],
                "gold_span_types": rec["gold_span_types"],
                "resp_prob": resp_val,
                "mean_tok_prob": float(p_tok.mean()) if valid_len > 0 else 0.0,
            }
            fused_records.append({**base_entry, "char_probs": char_fused})
            tok_records.append({**base_entry, "char_probs": char_tok})
            if return_preds:
                saved_preds.append(
                    {
                        "id": rec["id"],
                        "lang": rec["lang"],
                        "task_type": rec["task_type"],
                        "answer_len": rec["answer_len"],
                        "context_len": rec["context_len"],
                        "answer_text": rec["answer"],
                        "gold_spans": rec["gold_spans"],
                        "gold_span_types": rec["gold_span_types"],
                        "offsets": [[int(s), int(e)] for s, e in offsets],
                        "fused_tok_probs": [round(float(x), 4) for x in p_fused],
                        "tok_probs": [round(float(x), 4) for x in p_tok],
                        "resp_prob": round(resp_val, 4) if resp_val is not None else None,
                    }
                )

    if dataset_name == "psiloqa":
        m_default = compute_psiloqa_metrics(fused_records, threshold=0.5)
        best_thr = tune_global_threshold(fused_records, "psiloqa")
        m_tuned = compute_psiloqa_metrics(fused_records, threshold=best_thr)

        t_default = compute_psiloqa_metrics(tok_records, threshold=0.5)
        t_thr = tune_global_threshold(tok_records, "psiloqa")
        t_tuned = compute_psiloqa_metrics(tok_records, threshold=t_thr)
        res: dict[str, Any] = {
            "default_05": m_default,
            "tuned_dev": m_tuned,
            "best_threshold": best_thr,
            "tok_only_default_05": t_default,
            "tok_only_tuned_dev": t_tuned,
            "tok_only_best_threshold": t_thr,
        }
    else:
        m_default = compute_ragtruth_metrics(fused_records, threshold=0.5)
        best_thr = tune_global_threshold(fused_records, "ragtruth")
        m_tuned = compute_ragtruth_metrics(fused_records, threshold=best_thr)

        t_default = compute_ragtruth_metrics(tok_records, threshold=0.5)
        t_thr = tune_global_threshold(tok_records, "ragtruth")
        t_tuned = compute_ragtruth_metrics(tok_records, threshold=t_thr)
        res = {
            "default_05": m_default,
            "tuned_dev": m_tuned,
            "best_threshold": best_thr,
            "tok_only_default_05": t_default,
            "tok_only_tuned_dev": t_tuned,
            "tok_only_best_threshold": t_thr,
        }
        if any(r["resp_prob"] is not None for r in fused_records):
            res["tuned_dev_with_gate"] = compute_ragtruth_metrics(
                fused_records, threshold=best_thr, resp_threshold=0.5
            )
            res["tok_only_tuned_dev_with_gate"] = compute_ragtruth_metrics(
                tok_records, threshold=t_thr, resp_threshold=0.5
            )

    if last_fuse_alpha is not None:
        res["fuse_alpha"] = round(last_fuse_alpha, 6)
    return res, (saved_preds if return_preds else None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["psiloqa", "ragtruth"], required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None, help="Smoke test step cap")
    parser.add_argument("--layer_lr_decay", type=float, default=None)
    parser.add_argument("--save_ckpt", type=str, default=None)
    parser.add_argument("--save_dev_preds", type=str, default=None)
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    raw_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else raw_cfg.get("seed", 42))
    epochs = int(args.epochs if args.epochs is not None else raw_cfg.get("epochs", 2))
    batch_size = int(args.batch_size if args.batch_size is not None else raw_cfg.get("batch_size", 2))
    grad_accum = int(args.grad_accum if args.grad_accum is not None else raw_cfg.get("grad_accum", 8))
    max_length = int(args.max_length if args.max_length is not None else raw_cfg.get("max_length", 1536))
    max_answer_len = int(raw_cfg.get("max_answer_len", 512))
    lr_backbone = float(raw_cfg.get("learning_rate_backbone", 3e-5))
    lr_head = float(raw_cfg.get("learning_rate_head", 1.5e-4))
    weight_decay = float(raw_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(raw_cfg.get("warmup_ratio", 0.1))
    layer_lr_decay = float(
        args.layer_lr_decay if args.layer_lr_decay is not None else raw_cfg.get("layer_lr_decay", 1.0)
    )
    disable_tqdm = os.environ.get("TQDM_DISABLE") == "1"

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    print(
        f"[{raw_cfg['exp_id']} {raw_cfg['name']}] dataset={args.dataset} mode={args.mode} "
        f"device={device} amp={amp_dtype} llrd={layer_lr_decay}",
        flush=True,
    )

    cfg = CrossSpanConfig(
        backbone_name=raw_cfg.get("backbone_name", "jhu-clsp/mmBERT-base"),
        use_focal_bce=bool(raw_cfg.get("use_focal_bce", False)),
        focal_gamma=float(raw_cfg.get("focal_gamma", 2.0)),
        use_soft_iou=bool(raw_cfg.get("use_soft_iou", False)),
        soft_iou_weight=float(raw_cfg.get("soft_iou_weight", 0.5)),
        use_cross_verify=bool(raw_cfg.get("use_cross_verify", False)),
        cv_dim=(int(raw_cfg["cv_dim"]) if raw_cfg.get("cv_dim") is not None else None),
        cv_num_heads=int(raw_cfg.get("cv_num_heads", 8)),
        cv_dropout=float(raw_cfg.get("cv_dropout", 0.1)),
        cv_layerscale_init=float(raw_cfg.get("cv_layerscale_init", 0.01)),
        use_word_adapter=bool(raw_cfg.get("use_word_adapter", False)),
        word_adapter_dropout=float(raw_cfg.get("word_adapter_dropout", 0.1)),
        word_pre_ln=bool(raw_cfg.get("word_pre_ln", False)),
        word_layerscale_init=float(raw_cfg.get("word_layerscale_init", 0.01)),
        use_biaffine=bool(raw_cfg.get("use_biaffine", False)),
        biaffine_dim=int(raw_cfg.get("biaffine_dim", 192)),
        biaffine_max_width=int(raw_cfg.get("biaffine_max_width", 32)),
        biaffine_weight=float(raw_cfg.get("biaffine_weight", 0.5)),
        biaffine_focal_gamma=float(raw_cfg.get("biaffine_focal_gamma", 2.0)),
        biaffine_bias_init=float(raw_cfg.get("biaffine_bias_init", -5.0)),
        biaffine_fuse_lambda=float(raw_cfg.get("biaffine_fuse_lambda", 0.6)),
        biaffine_fusion_mode=str(raw_cfg.get("biaffine_fusion_mode", "linear_prob")),
        fuse_alpha_init=float(raw_cfg.get("fuse_alpha_init", 0.0)),
        fuse_alpha_lr_mult=float(raw_cfg.get("fuse_alpha_lr_mult", 1.0)),
        use_response_gate=bool(raw_cfg.get("use_response_gate", False)),
        response_gate_weight=float(raw_cfg.get("response_gate_weight", 0.25)),
        response_lse_tau=float(raw_cfg.get("response_lse_tau", 2.0)),
        resp_lse_length_norm=bool(raw_cfg.get("resp_lse_length_norm", False)),
        detach_resp_lse=bool(raw_cfg.get("detach_resp_lse", False)),
        use_cf_loss=bool(raw_cfg.get("use_cf_loss", False)),
        cf_weight=float(raw_cfg.get("cf_weight", 0.2)),
        cf_margin=float(raw_cfg.get("cf_margin", 0.4)),
        word_cons_weight=float(raw_cfg.get("word_cons_weight", 0.0)),
        msd_samples=int(raw_cfg.get("msd_samples", 1)),
        use_layer_mix=bool(raw_cfg.get("use_layer_mix", False)),
        head_dropout=float(raw_cfg.get("head_dropout", 0.1)),
        max_answer_len=max_answer_len,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.backbone_name, use_fast=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    train_records = load_dataset_split(args.dataset, "train", mode=args.mode)
    val_split = "validation" if (args.mode == "full" and args.dataset == "psiloqa") else "dev"
    val_records = load_dataset_split(args.dataset, val_split, mode=args.mode)

    train_ds = SpanDetectionDataset(train_records, tokenizer, max_length, max_answer_len, cfg.biaffine_max_width)
    val_ds = SpanDetectionDataset(val_records, tokenizer, max_length, max_answer_len, cfg.biaffine_max_width)
    collate_fn = make_collate_fn(pad_id, cfg.biaffine_max_width)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    model = CrossSpanMMBERT(cfg)
    model.enable_gradient_checkpointing()
    model.to(device)
    param_stats = model.count_parameters()
    print(
        f"Params: total={param_stats['total']:,} backbone={param_stats['backbone']:,} "
        f"added={param_stats['added']:,} ({100*param_stats['added']/param_stats['backbone']:.2f}%)",
        flush=True,
    )

    param_groups = build_optimizer_param_groups(
        model,
        lr_backbone=lr_backbone,
        lr_head=lr_head,
        weight_decay=weight_decay,
        layer_lr_decay=layer_lr_decay,
        fuse_alpha_lr_mult=cfg.fuse_alpha_lr_mult,
    )
    optimizer = torch.optim.AdamW(param_groups, foreach=False)

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = int(total_opt_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max(1, total_opt_steps))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    global_step = 0
    history: list[dict[str, Any]] = []
    biaffine_warmup_batches = max(1, int(0.5 * len(train_loader)))
    best_score = -1.0
    best_epoch: int | None = None
    best_val: dict[str, Any] | None = None
    best_preds: list[dict[str, Any]] | None = None
    want_preds = args.save_dev_preds is not None

    for ep in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batches_seen = 0
        pbar = tqdm(train_loader, desc=f"Ep {ep+1}/{epochs}", leave=False, disable=disable_tqdm)
        for step_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            role_ids = batch["role_ids"].to(device, non_blocking=True)
            ans_gather_idx = batch["ans_gather_idx"].to(device, non_blocking=True)
            ans_gather_mask = batch["ans_gather_mask"].to(device, non_blocking=True)
            word_group_ids = batch["word_group_ids"].to(device, non_blocking=True)
            token_labels = batch["token_labels"].to(device, non_blocking=True)
            span_labels = batch["span_labels"].to(device, non_blocking=True)
            resp_labels = batch["resp_labels"].to(device, non_blocking=True)

            total_batches_done = ep * len(train_loader) + step_idx + 1
            bi_scale = min(1.0, total_batches_done / biaffine_warmup_batches)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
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
                    biaffine_warmup_scale=bi_scale,
                )
                loss = out["loss"] / grad_accum

            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += float(out["loss"].detach().item())
            batches_seen += 1
            del out, loss

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                if use_fp16:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            if not disable_tqdm:
                pbar.set_postfix(loss=f"{running_loss/batches_seen:.4f}")
            if args.max_steps is not None and (step_idx + 1) >= args.max_steps:
                break

        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
        elapsed = time.time() - t0
        if args.max_steps is not None:
            print(
                f"SMOKE TEST DONE: {args.max_steps} batches in {elapsed:.1f}s "
                f"({elapsed/args.max_steps:.2f}s/batch), peak VRAM={peak_gb:.2f} GB, "
                f"avg_loss={running_loss/max(1,batches_seen):.4f}",
                flush=True,
            )
            break

        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_metrics, ep_preds = evaluate(
            model, val_loader, val_records, args.dataset, device, amp_dtype, return_preds=want_preds
        )
        ep_row = {
            "epoch": ep + 1,
            "train_loss": round(running_loss / max(1, batches_seen), 5),
            "elapsed_sec": round(elapsed, 1),
            "peak_vram_gb": round(peak_gb, 3),
            "val": val_metrics,
        }
        history.append(ep_row)

        score = _primary_score(val_metrics, args.dataset)
        if score > best_score:
            best_score = score
            best_epoch = ep + 1
            best_val = val_metrics
            best_preds = ep_preds
            if args.save_ckpt:
                ckpt_path = Path(args.save_ckpt)
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt_path)

        alpha_str = f" alpha={val_metrics['fuse_alpha']:.4f}" if "fuse_alpha" in val_metrics else ""
        if args.dataset == "psiloqa":
            m = val_metrics["tuned_dev"]
            tm = val_metrics["tok_only_tuned_dev"]
            print(
                f"  Ep {ep+1}: loss={ep_row['train_loss']:.4f} IoU={m['mean_iou']*100:.2f}% "
                f"(tok={tm['mean_iou']*100:.2f}% def05={val_metrics['default_05']['mean_iou']*100:.2f}%) "
                f"AP={m['mean_ap']*100:.2f}% gap={m['ap_minus_iou']*100:.2f} "
                f"weak4={m['weak4_iou']*100:.2f}% thr={val_metrics['best_threshold']}"
                f"{alpha_str} VRAM={peak_gb:.2f}GB t={elapsed:.0f}s",
                flush=True,
            )
        else:
            m = val_metrics["tuned_dev"]
            tm = val_metrics["tok_only_tuned_dev"]
            print(
                f"  Ep {ep+1}: loss={ep_row['train_loss']:.4f} SpanF1={m['span_f1']*100:.2f}% "
                f"(tok={tm['span_f1']*100:.2f}% def05={val_metrics['default_05']['span_f1']*100:.2f}%) "
                f"ExF1={m['example_f1']*100:.2f}% P={m['span_precision']*100:.2f}% "
                f"R={m['span_recall']*100:.2f}% thr={val_metrics['best_threshold']}"
                f"{alpha_str} VRAM={peak_gb:.2f}GB t={elapsed:.0f}s",
                flush=True,
            )

    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    total_sec = time.time() - t0
    if args.save_dev_preds and best_preds is not None and args.max_steps is None:
        _write_jsonl(Path(args.save_dev_preds), best_preds)
        print(f"Saved best-epoch ({best_epoch}) dev preds to {args.save_dev_preds}", flush=True)

    payload = {
        "exp_id": raw_cfg["exp_id"],
        "name": raw_cfg["name"],
        "dataset": args.dataset,
        "mode": args.mode,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_length": max_length,
        "layer_lr_decay": layer_lr_decay,
        "device": str(device),
        "bf16": use_bf16,
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        "params": param_stats,
        "peak_vram_gb": round(peak_gb, 3),
        "total_sec": round(total_sec, 1),
        "history": history,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "final_val": history[-1]["val"] if history else None,
        "config": cfg.to_dict(),
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
