"""Summarize & diagnose a completed Kaggle round directory (metrics, slices, CV postprocess)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.span_detection.postprocess import (
    kfold_cv_calibrate_psiloqa,
    kfold_cv_calibrate_ragtruth,
    load_dev_preds,
)


def _fmt(val: float | None, pct: bool = True) -> str:
    if val is None:
        return "—"
    try:
        v = float(val)
        if v != v:  # NaN
            return "NaN"
        return f"{v * 100:.2f}%" if pct else f"{v:.4f}"
    except Exception:
        return str(val)


def summarize_one(json_path: Path, run_cv: bool = False) -> dict[str, Any]:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    ds = d.get("dataset", "")
    bv = d.get("best_val") or d.get("final_val") or {}
    fv = d.get("final_val") or {}
    td = bv.get("tuned_dev", {})
    df05 = bv.get("default_05", {})
    ttd = bv.get("tok_only_tuned_dev", {})

    row: dict[str, Any] = {
        "file": json_path.name,
        "name": d.get("name"),
        "dataset": ds,
        "mode": d.get("mode"),
        "seed": d.get("seed"),
        "best_epoch": d.get("best_epoch"),
        "epochs": d.get("epochs"),
        "fuse_alpha": bv.get("fuse_alpha"),
        "best_thr": bv.get("best_threshold"),
        "tok_thr": bv.get("tok_only_best_threshold"),
        "peak_vram_gb": d.get("peak_vram_gb"),
        "total_sec": d.get("total_sec"),
        "amp_dtype": d.get("amp_dtype"),
    }

    if ds == "psiloqa":
        row["primary"] = td.get("mean_iou")
        row["tok_only_primary"] = ttd.get("mean_iou")
        row["def05"] = df05.get("mean_iou")
        row["final_primary"] = fv.get("tuned_dev", {}).get("mean_iou")
        row["ap"] = td.get("mean_ap")
        row["gap"] = td.get("ap_minus_iou")
        row["weak4"] = td.get("weak4_iou")
        row["frag"] = td.get("short_span_frag_rate")
        row["en_iou"] = td.get("en_iou")
        pl = td.get("per_lang", {})
        worst = sorted(pl.items(), key=lambda kv: kv[1].get("iou", 0.0))[:4]
        row["worst4_langs"] = {k: round(v.get("iou", 0.0) * 100, 2) for k, v in worst}
    else:
        row["primary"] = td.get("span_f1")
        row["tok_only_primary"] = ttd.get("span_f1")
        row["def05"] = df05.get("span_f1")
        row["final_primary"] = fv.get("tuned_dev", {}).get("span_f1")
        row["ex_f1"] = td.get("example_f1")
        row["precision"] = td.get("span_precision")
        row["recall"] = td.get("span_recall")
        row["summ_f1"] = td.get("per_task", {}).get("Summary", {}).get("span_f1")
        row["qa_f1"] = td.get("per_task", {}).get("QA", {}).get("span_f1")
        row["d2t_f1"] = td.get("per_task", {}).get("Data2txt", {}).get("span_f1")
        row["q75_f1"] = td.get("long_ctx_span_f1")
        row["conflict_r"] = td.get("conflict_char_recall")
        row["baseless_r"] = td.get("baseless_char_recall")
        gate = bv.get("tuned_dev_with_gate", {})
        if gate:
            row["with_gate_f1"] = gate.get("span_f1")

    preds_path = json_path.with_name(json_path.stem + "_dev_preds.jsonl")
    if run_cv and preds_path.exists():
        recs = load_dev_preds(preds_path, prob_key="fused_tok_probs")
        if ds == "psiloqa":
            cv0 = kfold_cv_calibrate_psiloqa(recs, n_splits=5, bridge_gap=0)
            cv1 = kfold_cv_calibrate_psiloqa(recs, n_splits=5, bridge_gap=1)
            row["cv_global_iou"] = cv0["global_cv"]["mean_iou"]
            row["cv_lang_iou"] = cv0["per_lang_cv"]["mean_iou"]
            row["cv_global_bridge1_iou"] = cv1["global_cv"]["mean_iou"]
            row["cv_global_bridge1_frag"] = cv1["global_cv"]["short_span_frag_rate"]
        else:
            cv0 = kfold_cv_calibrate_ragtruth(recs, n_splits=5, bridge_gap=0)
            cv1 = kfold_cv_calibrate_ragtruth(recs, n_splits=5, bridge_gap=1)
            row["cv_global_f1"] = cv0["global_cv"]["span_f1"]
            row["cv_task_f1"] = cv0["per_task_cv"]["span_f1"]
            row["cv_global_bridge1_f1"] = cv1["global_cv"]["span_f1"]
            if "global_plus_gate_cv" in cv0:
                row["cv_gate_f1"] = cv0["global_plus_gate_cv"]["span_f1"]
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("round_dir", type=str)
    parser.add_argument("--cv", action="store_true", help="Also compute 5-fold OOF postprocess metrics")
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    rdir = Path(args.round_dir)
    rows = []
    for jp in sorted(rdir.glob("*.json")):
        if jp.name in ("run_manifest.json", "summary.json", "champion_tracker.json", "active_kernel.json", "significance_summary.json") or jp.name.startswith("jobs_"):
            continue
        rows.append(summarize_one(jp, run_cv=args.cv))

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in rows:
        if r["dataset"] == "psiloqa":
            print(
                f"{r['file']}: ep={r['best_epoch']}/{r['epochs']} IoU={_fmt(r['primary'])} "
                f"tok={_fmt(r['tok_only_primary'])} def05={_fmt(r['def05'])} "
                f"AP={_fmt(r['ap'])} gap={_fmt(r['gap'], pct=False)} weak4={_fmt(r['weak4'])} "
                f"frag={_fmt(r['frag'])} alpha={r['fuse_alpha']} thr={r['best_thr']} worst4={r['worst4_langs']} "
                f"t={r['total_sec']}s"
            )
            if args.cv and "cv_global_iou" in r:
                print(
                    f"   CV: global={_fmt(r['cv_global_iou'])} per_lang={_fmt(r['cv_lang_iou'])} "
                    f"bridge1={_fmt(r['cv_global_bridge1_iou'])} (frag={_fmt(r['cv_global_bridge1_frag'])})"
                )
        else:
            print(
                f"{r['file']}: ep={r['best_epoch']}/{r['epochs']} SpanF1={_fmt(r['primary'])} "
                f"tok={_fmt(r['tok_only_primary'])} def05={_fmt(r['def05'])} "
                f"ExF1={_fmt(r['ex_f1'])} Summ={_fmt(r['summ_f1'])} Q75={_fmt(r['q75_f1'])} "
                f"C_R={_fmt(r['conflict_r'])} B_R={_fmt(r['baseless_r'])} "
                f"gate={_fmt(r.get('with_gate_f1'))} alpha={r['fuse_alpha']} thr={r['best_thr']} "
                f"t={r['total_sec']}s"
            )
            if args.cv and "cv_global_f1" in r:
                print(
                    f"   CV: global={_fmt(r['cv_global_f1'])} per_task={_fmt(r['cv_task_f1'])} "
                    f"bridge1={_fmt(r['cv_global_bridge1_f1'])} gate={_fmt(r.get('cv_gate_f1'))}"
                )


if __name__ == "__main__":
    main()
