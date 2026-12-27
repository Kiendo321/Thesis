"""Generate publication-ready thesis figures (PNG 300dpi + PDF) into report/figures/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_hill_climbing_progression(
    history_rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    """Plot RAGTruth Micro Span-F1 and PsiloQA Macro Char-IoU across accepted/tested rounds."""
    rt_rows = [r for r in history_rows if r.get("dataset") == "ragtruth"]
    ps_rows = [r for r in history_rows if r.get("dataset") == "psiloqa"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, rows, title, ylabel in (
        (axes[0], rt_rows, "RAGTruth (Zero-Overlap Dev) — Micro Span-F1", "Micro Character Span-F1 (%)"),
        (axes[1], ps_rows, "PsiloQA (Dev/Val) — Macro Character-IoU", "Macro-Lang Character-IoU (%)"),
    ):
        if not rows:
            ax.text(0.5, 0.5, "No runs yet", ha="center", va="center")
            ax.set_title(title)
            continue
        labels = [r["label"] for r in rows]
        vals = [float(r["score"]) * 100.0 for r in rows]
        statuses = [r.get("status", "tested") for r in rows]
        colors = [
            "#1f77b4" if s == "baseline" else ("#2ca02c" if s == "accept" else "#d62728")
            for s in statuses
        ]
        x = np.arange(len(labels))
        bars = ax.bar(x, vals, color=colors, edgecolor="#222222", linewidth=0.6, alpha=0.88)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ymin = max(0.0, min(vals) - 6.0)
        ymax = min(100.0, max(vals) + 4.0)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#1f77b4", label="Baseline / Ref"),
        plt.Rectangle((0, 0), 1, 1, color="#2ca02c", label="Accepted / Champion"),
        plt.Rectangle((0, 0), 1, 1, color="#d62728", label="Reverted / Pruned"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    _save_both(fig, out_dir, "fig_kaggle_hill_climbing_progression")


def plot_error_slices(
    ragtruth_compare: list[dict[str, Any]],
    psiloqa_compare: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    """Plot 4 diagnostic slices: Summary/Q75, Conflict vs Baseless Recall, Weak4/AP-IoU gap, Frag."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))

    # Top-left: RAGTruth task slices
    ax = axes[0, 0]
    if ragtruth_compare:
        names = [r["label"] for r in ragtruth_compare]
        x = np.arange(len(names))
        w = 0.25
        overall = [r["span_f1"] * 100 for r in ragtruth_compare]
        summ = [r["summary_f1"] * 100 for r in ragtruth_compare]
        q75 = [r["q75_f1"] * 100 for r in ragtruth_compare]
        ax.bar(x - w, overall, w, label="Overall Span-F1", color="#1f77b4")
        ax.bar(x, summ, w, label="Summary Span-F1", color="#ff7f0e")
        ax.bar(x + w, q75, w, label="Long-Ctx Q75 F1", color="#9467bd")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.legend(fontsize=8)
    ax.set_ylabel("Micro Span-F1 (%)")
    ax.set_title("RAGTruth Hard Task & Context Slices", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Top-right: Conflict vs Baseless recall
    ax = axes[0, 1]
    if ragtruth_compare:
        names = [r["label"] for r in ragtruth_compare]
        x = np.arange(len(names))
        w = 0.34
        c_rec = [r["conflict_recall"] * 100 for r in ragtruth_compare]
        b_rec = [r["baseless_recall"] * 100 for r in ragtruth_compare]
        ax.bar(x - w / 2, c_rec, w, label="Conflict Char Recall", color="#d62728")
        ax.bar(x + w / 2, b_rec, w, label="Baseless Char Recall", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.legend(fontsize=8)
    ax.set_ylabel("Character Recall (%)")
    ax.set_title("RAGTruth Conflict vs Baseless Recall", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Bottom-left: PsiloQA IoU / weak4 / AP
    ax = axes[1, 0]
    if psiloqa_compare:
        names = [r["label"] for r in psiloqa_compare]
        x = np.arange(len(names))
        w = 0.25
        iou = [r["mean_iou"] * 100 for r in psiloqa_compare]
        weak4 = [r["weak4_iou"] * 100 for r in psiloqa_compare]
        ap = [r["mean_ap"] * 100 for r in psiloqa_compare]
        ax.bar(x - w, iou, w, label="Macro IoU", color="#1f77b4")
        ax.bar(x, weak4, w, label="Weak-4 IoU", color="#ff7f0e")
        ax.bar(x + w, ap, w, label="Macro AP", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.legend(fontsize=8)
    ax.set_ylabel("Score (%)")
    ax.set_title("PsiloQA Calibration & Weak-4 Languages", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Bottom-right: Short-span fragmentation rate
    ax = axes[1, 1]
    if psiloqa_compare:
        names = [r["label"] for r in psiloqa_compare]
        x = np.arange(len(names))
        frag = [r["frag_rate"] * 100 for r in psiloqa_compare]
        bars = ax.bar(x, frag, color="#8c564b", alpha=0.85, edgecolor="#222")
        for bar, v in zip(bars, frag):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Fragmentation Rate (%) — lower is better")
    ax.set_title("PsiloQA Short-Span Fragmentation", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    _save_both(fig, out_dir, "fig_kaggle_error_slices")


def plot_psiloqa_per_lang(
    series_list: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    """Plot per-language Character-IoU comparison across selected models."""
    if not series_list:
        return
    langs = sorted({l for s in series_list for l in s["per_lang"].keys()})
    x = np.arange(len(langs))
    w = 0.8 / max(1, len(series_list))

    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for idx, s in enumerate(series_list):
        vals = [s["per_lang"].get(l, {}).get("iou", 0.0) * 100.0 for l in langs]
        ax.bar(x + (idx - (len(series_list) - 1) / 2.0) * w, vals, w, label=s["label"], color=palette[idx % len(palette)])
    ax.set_xticks(x)
    ax.set_xticklabels([l.upper() for l in langs], fontsize=8.5)
    ax.set_ylabel("Character-IoU (%)")
    ax.set_title("PsiloQA Per-Language Character-IoU Comparison", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, ncol=min(4, len(series_list)))
    fig.tight_layout()
    _save_both(fig, out_dir, "fig_kaggle_psiloqa_per_lang")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_json", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="report/figures")
    args = parser.parse_args()

    data = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    plot_hill_climbing_progression(data.get("progression", []), out_dir)
    plot_error_slices(data.get("ragtruth_compare", []), data.get("psiloqa_compare", []), out_dir)
    if data.get("psiloqa_per_lang"):
        plot_psiloqa_per_lang(data["psiloqa_per_lang"], out_dir)
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()
