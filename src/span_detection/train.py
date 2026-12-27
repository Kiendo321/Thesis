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


@torch.no_grad()
def evaluate(
    model: CrossSpanMMBERT,
    loader: DataLoader,
    raw_records: list[dict[str, Any]],
    dataset_name: str,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    model.eval()
    eval_records: list[dict[str, Any]] = []

    for batch in tqdm(loader, desc=f"Eval {dataset_name}", leave=False):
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
        ans_mask_np = batch["ans_gather_mask"].numpy()

        for b_i, rec_idx in enumerate(batch["indices"]):
            rec = raw_records[rec_idx]
            valid_len = int(ans_mask_np[b_i].sum())
            offsets = batch["offsets_list"][b_i][:valid_len]
            p_vec = fused_probs[b_i, :valid_len]
            char_probs = project_token_probs_to_char_probs(p_vec, offsets, rec["answer_len"])
            entry = {
                "id": rec["id"],
                "lang": rec["lang"],
                "task_type": rec["task_type"],
                "answer_len": rec["answer_len"],
                "context_len": rec["context_len"],
                "answer_text": rec["answer"],
                "gold_spans": rec["gold_spans"],
                "gold_span_types": rec["gold_span_types"],
                "char_probs": char_probs,
                "resp_prob": float(resp_probs[b_i]) if resp_probs is not None else None,
                "mean_tok_prob": float(tok_probs[b_i, :valid_len].mean()) if valid_len > 0 else 0.0,
            }
            eval_records.append(entry)

    if dataset_name == "psiloqa":
        m_default = compute_psiloqa_metrics(eval_records, threshold=0.5)
        best_thr = tune_global_threshold(eval_records, "psiloqa")
        m_tuned = compute_psiloqa_metrics(eval_records, threshold=best_thr)
        return {"default_05": m_default, "tuned_dev": m_tuned, "best_threshold": best_thr}

    m_default = compute_ragtruth_metrics(eval_records, threshold=0.5)
    best_thr = tune_global_threshold(eval_records, "ragtruth")
    m_tuned = compute_ragtruth_metrics(eval_records, threshold=best_thr)
    res: dict[str, Any] = {"default_05": m_default, "tuned_dev": m_tuned, "best_threshold": best_thr}
    if any(r["resp_prob"] is not None for r in eval_records):
        res["tuned_dev_with_gate"] = compute_ragtruth_metrics(
            eval_records, threshold=best_thr, resp_threshold=0.5
        )
    return res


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
    parser.add_argument("--save_ckpt", type=str, default=None)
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

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    print(f"[{raw_cfg['exp_id']} {raw_cfg['name']}] dataset={args.dataset} mode={args.mode} device={device} amp={amp_dtype}")

    cfg = CrossSpanConfig(
        backbone_name=raw_cfg.get("backbone_name", "jhu-clsp/mmBERT-base"),
        use_focal_bce=bool(raw_cfg.get("use_focal_bce", False)),
        focal_gamma=float(raw_cfg.get("focal_gamma", 2.0)),
        use_soft_iou=bool(raw_cfg.get("use_soft_iou", False)),
        soft_iou_weight=float(raw_cfg.get("soft_iou_weight", 0.5)),
        use_cross_verify=bool(raw_cfg.get("use_cross_verify", False)),
        cv_num_heads=int(raw_cfg.get("cv_num_heads", 8)),
        cv_dropout=float(raw_cfg.get("cv_dropout", 0.1)),
        cv_layerscale_init=float(raw_cfg.get("cv_layerscale_init", 0.01)),
        use_word_adapter=bool(raw_cfg.get("use_word_adapter", False)),
        word_adapter_dropout=float(raw_cfg.get("word_adapter_dropout", 0.1)),
        use_biaffine=bool(raw_cfg.get("use_biaffine", False)),
        biaffine_dim=int(raw_cfg.get("biaffine_dim", 192)),
        biaffine_max_width=int(raw_cfg.get("biaffine_max_width", 32)),
        biaffine_weight=float(raw_cfg.get("biaffine_weight", 0.5)),
        biaffine_bias_init=float(raw_cfg.get("biaffine_bias_init", -5.0)),
        biaffine_fuse_lambda=float(raw_cfg.get("biaffine_fuse_lambda", 0.6)),
        use_response_gate=bool(raw_cfg.get("use_response_gate", False)),
        response_gate_weight=float(raw_cfg.get("response_gate_weight", 0.25)),
        response_lse_tau=float(raw_cfg.get("response_lse_tau", 2.0)),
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
    print(f"Params: total={param_stats['total']:,} backbone={param_stats['backbone']:,} added={param_stats['added']:,} ({100*param_stats['added']/param_stats['backbone']:.2f}%)")

    backbone_params = list(model.backbone.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ],
        foreach=False,
    )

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

    for ep in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batches_seen = 0
        pbar = tqdm(train_loader, desc=f"Ep {ep+1}/{epochs}", leave=False)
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

            pbar.set_postfix(loss=f"{running_loss/batches_seen:.4f}")
            if args.max_steps is not None and (step_idx + 1) >= args.max_steps:
                break

        peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
        elapsed = time.time() - t0
        if args.max_steps is not None:
            print(f"SMOKE TEST DONE: {args.max_steps} batches in {elapsed:.1f}s ({elapsed/args.max_steps:.2f}s/batch), peak VRAM={peak_gb:.2f} GB, avg_loss={running_loss/max(1,batches_seen):.4f}")
            break

        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_metrics = evaluate(model, val_loader, val_records, args.dataset, device, amp_dtype)
        ep_row = {
            "epoch": ep + 1,
            "train_loss": round(running_loss / max(1, batches_seen), 5),
            "elapsed_sec": round(elapsed, 1),
            "peak_vram_gb": round(peak_gb, 3),
            "val": val_metrics,
        }
        history.append(ep_row)
        if args.dataset == "psiloqa":
            m = val_metrics["tuned_dev"]
            print(f"  Ep {ep+1}: loss={ep_row['train_loss']:.4f} IoU={m['mean_iou']*100:.2f}% AP={m['mean_ap']*100:.2f}% gap={m['ap_minus_iou']*100:.2f} weak4={m['weak4_iou']*100:.2f}% thr={val_metrics['best_threshold']} VRAM={peak_gb:.2f}GB t={elapsed:.0f}s")
        else:
            m = val_metrics["tuned_dev"]
            print(f"  Ep {ep+1}: loss={ep_row['train_loss']:.4f} SpanF1={m['span_f1']*100:.2f}% ExF1={m['example_f1']*100:.2f}% P={m['span_precision']*100:.2f}% R={m['span_recall']*100:.2f}% thr={val_metrics['best_threshold']} VRAM={peak_gb:.2f}GB t={elapsed:.0f}s")

    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    total_sec = time.time() - t0
    if args.save_ckpt and args.max_steps is None:
        ckpt_path = Path(args.save_ckpt)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)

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
        "device": str(device),
        "bf16": use_bf16,
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "fp32",
        "params": param_stats,
        "peak_vram_gb": round(peak_gb, 3),
        "total_sec": round(total_sec, 1),
        "history": history,
        "final_val": history[-1]["val"] if history else None,
        "config": cfg.to_dict(),
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
