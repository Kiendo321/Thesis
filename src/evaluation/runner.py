"""Unified evaluation runner with incremental JSONL checkpointing and anomaly watchdog."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from src.evaluation.llm_client import GeminiClient
from src.evaluation.metrics import compute_metrics

ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = ROOT / "data" / "eval"
RESULTS_DIR = ROOT / "experiments" / "results"


def load_split(dataset: str, split: str, limit: int | None = None) -> list[dict[str, Any]]:
    path = EVAL_DIR / f"{dataset}_{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Split not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    return rows


def check_anomalies(metrics: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    bacc = metrics.get("bacc", float("nan"))
    if math.isnan(bacc):
        warnings.append("NAN_BACC")
    elif bacc < 0.52:
        warnings.append(f"LOW_BACC({bacc:.4f}<0.52)")
    elif bacc > 0.98:
        warnings.append(f"SUSPECT_LEAKAGE_HIGH_BACC({bacc:.4f}>0.98)")
    per = metrics.get("parse_error_rate", 0.0)
    if per > 0.05:
        warnings.append(f"HIGH_PARSE_ERROR({per:.4f}>0.05)")
    ppr = metrics.get("pred_pos_rate", 0.5)
    if ppr < 0.05 or ppr > 0.95:
        warnings.append(f"MAJORITY_CLASS_COLLAPSE(pred_pos_rate={ppr:.4f})")
    return warnings


def run_evaluation(
    *,
    exp_id: str,
    dataset: str,
    split: str,
    records: list[dict[str, Any]],
    predict_fn: Callable[[dict[str, Any], GeminiClient], dict[str, Any]],
    client: GeminiClient,
    max_workers: int = 3,
    results_dir: Path = RESULTS_DIR,
    save_prefix: str | None = None,
    resume: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run prediction over records with per-sample checkpointing and return metrics summary."""
    results_dir.mkdir(parents=True, exist_ok=True)
    prefix = save_prefix or f"{exp_id}_{dataset}_{split}"
    preds_path = results_dir / f"{prefix}_preds.jsonl"
    metrics_path = results_dir / f"{prefix}_metrics.json"

    existing: dict[str, dict[str, Any]] = {}
    if resume and preds_path.exists():
        with preds_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["id"]] = rec

    todo = [r for r in records if r["id"] not in existing]
    client.reset_stats()
    t0 = time.time()

    if todo:
        mode = "a" if (resume and preds_path.exists()) else "w"
        with preds_path.open(mode, encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {pool.submit(predict_fn, rec, client): rec for rec in todo}
                for fut in as_completed(futs):
                    rec = futs[fut]
                    pred = fut.result()
                    row = {
                        "id": rec["id"],
                        "dataset": rec["dataset"],
                        "group_id": rec["group_id"],
                        "lang": rec["lang"],
                        "gold_label": rec["label"],
                        "gold_str": rec["label_str"],
                        "pred_label": pred.get("pred_label"),
                        "pred_str": pred.get("pred_str", "PARSE_FAIL"),
                        "raw_output": pred.get("raw_output", ""),
                        "finish_reason": pred.get("finish_reason", ""),
                        "prompt_tokens": pred.get("prompt_tokens", 0),
                        "output_tokens": pred.get("output_tokens", 0),
                        "n_calls": pred.get("n_calls", 1),
                        "extra": pred.get("extra", {}),
                    }
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_f.flush()
                    existing[rec["id"]] = row

    elapsed = round(time.time() - t0, 2)
    ordered = [existing[r["id"]] for r in records]

    # Rewrite ordered predictions cleanly if resumed/out-of-order
    with preds_path.open("w", encoding="utf-8") as out_f:
        for row in ordered:
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")

    y_true = [r["gold_label"] for r in ordered]
    y_pred = [r["pred_label"] for r in ordered]
    langs = [r["lang"] for r in ordered]
    metrics = compute_metrics(y_true, y_pred, langs)
    anomalies = check_anomalies(metrics)

    summary = {
        "exp_id": exp_id,
        "dataset": dataset,
        "split": split,
        "model": client.model,
        "temperature": client.temperature,
        "elapsed_sec": elapsed,
        "client_stats": dict(client.stats),
        "total_prompt_tokens": sum(r.get("prompt_tokens", 0) for r in ordered),
        "total_output_tokens": sum(r.get("output_tokens", 0) for r in ordered),
        "total_model_calls": sum(r.get("n_calls", 1) for r in ordered),
        "anomalies": anomalies,
        "metrics": metrics,
        "meta": extra_meta or {},
    }
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
