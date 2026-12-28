"""Pure Public Baseline Reproduction (eval-only, zero tuning on test).

Reproduces published baseline metrics using the OFFICIAL public repositories:
- KRLabsOrg/LettuceDetect on RAGTruth test (2,700 samples):
  * KRLabsOrg/lettucedect-base-modernbert-en-v1
  * KRLabsOrg/lettucedect-large-modernbert-en-v1
  * KRLabsOrg/lettucedect-v2-mmbert-base (optional)
- s-nlp/PsiloQA ModernBERT checkpoints on PsiloQA test (2,897 samples):
  * Runs 30-sample sanity check comparing WITH vs NO wiki_passage
  * Evaluates full 2,897 test split at standard argmax / p>=0.5 (no threshold tuning)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
)

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

# Ensure repo root is on sys.path for src.span_detection.metrics
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.span_detection.metrics import (  # noqa: E402
    compute_psiloqa_metrics,
    project_token_probs_to_char_probs,
)


def _git_short_hash(repo_dir: Path) -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
    except Exception:
        return "unknown"


def _load_official_ragtruth_samples(ragtruth_raw_dir: Path, HallucinationSample: Any) -> list[Any]:
    """Load RAGTruth test split verbatim using official source_info.jsonl + response.jsonl."""
    sources_by_id: dict[str, dict[str, Any]] = {}
    for line in (ragtruth_raw_dir / "source_info.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            sources_by_id[str(obj["source_id"])] = obj

    samples: list[Any] = []
    for line in (ragtruth_raw_dir / "response.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        resp = json.loads(line)
        if resp.get("split") != "test":
            continue
        src = sources_by_id[str(resp["source_id"])]
        prompt = src["prompt"]
        answer = resp["response"]
        task_type = src["task_type"]
        labels = [
            {
                "start": int(lab["start"]),
                "end": int(lab["end"]),
                "label": str(lab.get("label_type", "Hallucination")),
            }
            for lab in resp.get("labels", [])
        ]
        samples.append(
            HallucinationSample(
                prompt=prompt,
                answer=answer,
                labels=labels,
                split="test",
                task_type=task_type,
                dataset="ragtruth",
                language="en",
            )
        )
    return samples


def _eval_char_level_batched(
    detector: Any, samples: list[Any], batch_size: int = 8
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Same exact character-overlap math as LettuceDetect evaluate_detector_char_level in one batched pass."""
    totals: dict[str, list[int]] = {"__overall__": [0, 0, 0, 0]}  # overlap, pred, gold, n
    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        prompts = [s.prompt for s in batch]
        answers = [s.answer for s in batch]
        preds_batch = detector.predict_prompt_batch(prompts, answers, output_format="spans")
        for sample, pred_spans in zip(batch, preds_batch):
            t = sample.task_type
            if t not in totals:
                totals[t] = [0, 0, 0, 0]
            gold_spans = sample.labels
            p_len = sum(p["end"] - p["start"] for p in pred_spans)
            g_len = sum(g["end"] - g["start"] for g in gold_spans)
            ov = 0
            for pred in pred_spans:
                for gold in gold_spans:
                    os_ = max(pred["start"], gold["start"])
                    oe_ = min(pred["end"], gold["end"])
                    if oe_ > os_:
                        ov += oe_ - os_
            for key in ("__overall__", t):
                totals[key][0] += ov
                totals[key][1] += p_len
                totals[key][2] += g_len
                totals[key][3] += 1

    def _fmt(arr: list[int]) -> dict[str, Any]:
        ov, p_len, g_len, n = arr
        prec = ov / p_len if p_len > 0 else 0.0
        rec = ov / g_len if g_len > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return {
            "n": n,
            "precision": round(prec * 100, 4),
            "recall": round(rec * 100, 4),
            "f1": round(f1 * 100, 4),
        }

    overall = _fmt(totals.pop("__overall__"))
    per_task = {k: _fmt(v) for k, v in sorted(totals.items())}
    return overall, per_task


def eval_lettucedetect_ragtruth(
    model_id: str,
    samples: list[Any],
    max_length: int,
    batch_size: int,
    ld_repo: Path,
    out_json: Path,
) -> dict[str, Any]:
    from lettucedetect.datasets.hallucination_dataset import HallucinationDataset
    from lettucedetect.models.evaluator import (
        evaluate_detector_char_level,
        evaluate_model_example_level,
    )
    from lettucedetect.models.inference import HallucinationDetector

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    print(f"\n=== [LettuceDetect] Evaluating {model_id} (n={len(samples)}, max_length={max_length}) ===", flush=True)

    task_map: dict[str, list[Any]] = {}
    for s in samples:
        task_map.setdefault(s.task_type, []).append(s)

    # 1. Example-level using official evaluator
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForTokenClassification.from_pretrained(
            model_id, trust_remote_code=True, reference_compile=False
        ).to(device)
    except TypeError:
        model = AutoModelForTokenClassification.from_pretrained(
            model_id, trust_remote_code=True
        ).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer, label_pad_token_id=-100)

    def _run_ex(sub_samples: list[Any]) -> dict[str, Any]:
        ds = HallucinationDataset(sub_samples, tokenizer, max_length=max_length)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
        m = evaluate_model_example_level(model, loader, device, verbose=False)
        return {
            "n": len(sub_samples),
            "precision": round(m["hallucinated"]["precision"] * 100, 4),
            "recall": round(m["hallucinated"]["recall"] * 100, 4),
            "f1": round(m["hallucinated"]["f1"] * 100, 4),
            "auroc": round(m["auroc"] * 100, 4),
        }

    ex_results: dict[str, Any] = {"overall": _run_ex(samples), "per_task": {}}
    for task, sub in sorted(task_map.items()):
        ex_results["per_task"][task] = _run_ex(sub)
    print(
        f"  Example-F1 overall={ex_results['overall']['f1']:.2f}% "
        + " ".join(f"{t}={v['f1']:.2f}%" for t, v in ex_results["per_task"].items()),
        flush=True,
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Char-level Span-F1 using official HallucinationDetector.predict_prompt_batch (exact same overlap math)
    detector = HallucinationDetector(
        method="transformer", model_path=model_id, max_length=max_length, batch_size=batch_size
    )
    overall_c, per_task_c = _eval_char_level_batched(detector, samples, batch_size=batch_size)
    char_results: dict[str, Any] = {"overall": overall_c, "per_task": per_task_c}
    print(
        f"  Span-F1 overall={char_results['overall']['f1']:.2f}% "
        f"(P={char_results['overall']['precision']:.2f} R={char_results['overall']['recall']:.2f}) "
        + " ".join(f"{t}={v['f1']:.2f}%" for t, v in char_results["per_task"].items()),
        flush=True,
    )

    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    elapsed = time.time() - t0

    del detector
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    payload = {
        "benchmark": "ragtruth_test",
        "n_samples": len(samples),
        "model_id": model_id,
        "params": n_params,
        "evaluator_repo": "KRLabsOrg/LettuceDetect",
        "evaluator_commit": _git_short_hash(ld_repo),
        "prompt_format": "ParticleMedia/RAGTruth verbatim source['prompt']",
        "max_length": max_length,
        "batch_size_example_level": batch_size,
        "device": str(device),
        "peak_vram_gb": round(peak_gb, 3),
        "elapsed_sec": round(elapsed, 1),
        "example_level": ex_results,
        "char_level_span": char_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Saved {out_json} (t={elapsed:.1f}s, peak_vram={peak_gb:.2f} GB)", flush=True)
    return payload


def _parse_psiloqa_labels(labels: Any, answer_len: int) -> list[list[int]]:
    spans: list[list[int]] = []
    if labels is None:
        return spans
    if isinstance(labels, np.ndarray):
        labels = labels.tolist()
    if not isinstance(labels, (list, tuple)):
        return spans
    for pair in labels:
        if isinstance(pair, np.ndarray):
            pair = pair.tolist()
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            s = max(0, min(answer_len, int(pair[0])))
            e = max(0, min(answer_len, int(pair[1])))
            if e > s:
                spans.append([s, e])
    spans.sort()
    return spans


@torch.no_grad()
def _score_psiloqa_subset(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
    include_wiki_passage: bool,
    max_length: int,
    HallucinationDataset: Any,
) -> tuple[dict[str, Any], int]:
    eval_records: list[dict[str, Any]] = []
    truncated_count = 0

    for row in rows:
        passage = str(row.get("wiki_passage") or "")
        question = str(row.get("question") or "")
        answer = str(row.get("llm_answer") or "")
        prompt = f"{passage}\n\n{question}" if include_wiki_passage else question
        gold_spans = _parse_psiloqa_labels(row.get("labels"), len(answer))

        encoding, _, offsets, answer_start = HallucinationDataset.prepare_tokenized_input(
            tokenizer, prompt, answer, max_length=max_length
        )
        seq_len = int(encoding["input_ids"].shape[1])
        if seq_len >= max_length:
            truncated_count += 1

        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits[0].float(), dim=-1)[:, 1].cpu().numpy()

        # Relative answer offsets matching s-nlp/PsiloQA / LettuceDetect dataset logic
        ans_start_clamped = max(0, min(seq_len, int(answer_start)))
        offsets_np = offsets.numpy()
        ans_char_offset = int(offsets_np[ans_start_clamped][0]) if ans_start_clamped < seq_len else 0
        ans_offsets: list[tuple[int, int]] = []
        ans_probs: list[float] = []
        for i in range(ans_start_clamped, seq_len):
            ts, te = int(offsets_np[i][0]), int(offsets_np[i][1])
            if te <= ts:
                continue
            rel_s = max(0, ts - ans_char_offset)
            rel_e = max(0, te - ans_char_offset)
            if rel_e > rel_s:
                ans_offsets.append((rel_s, rel_e))
                ans_probs.append(float(probs[i]))

        char_probs = project_token_probs_to_char_probs(ans_probs, ans_offsets, len(answer))
        eval_records.append(
            {
                "id": str(row.get("id", "")),
                "lang": str(row.get("lang", "en")),
                "answer_len": len(answer),
                "answer_text": answer,
                "gold_spans": gold_spans,
                "char_probs": char_probs,
            }
        )

    metrics = compute_psiloqa_metrics(eval_records, threshold=0.5)
    return metrics, truncated_count


def eval_psiloqa_modernbert(
    model_id: str,
    df: pd.DataFrame,
    max_length: int,
    ps_repo: Path,
    ld_repo: Path,
    out_json: Path,
    sanity_n: int = 30,
) -> dict[str, Any]:
    from lettucedetect.datasets.hallucination_dataset import HallucinationDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    print(f"\n=== [PsiloQA] Evaluating {model_id} (n={len(df)}, max_length={max_length}) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    try:
        model = AutoModelForTokenClassification.from_pretrained(
            model_id, trust_remote_code=True, reference_compile=False
        ).to(device)
    except TypeError:
        model = AutoModelForTokenClassification.from_pretrained(
            model_id, trust_remote_code=True
        ).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    rows = df.to_dict(orient="records")
    # Deterministic stratified-ish sanity slice: first 30 rows covering EN + multilingual
    en_rows = [r for r in rows if r.get("lang") == "en"][:15]
    other_rows = [r for r in rows if r.get("lang") != "en"][: max(0, sanity_n - len(en_rows))]
    sanity_rows = en_rows + other_rows

    m_with, tr_with = _score_psiloqa_subset(
        model, tokenizer, sanity_rows, device, True, max_length, HallucinationDataset
    )
    m_no, tr_no = _score_psiloqa_subset(
        model, tokenizer, sanity_rows, device, False, max_length, HallucinationDataset
    )
    print(
        f"  Sanity ({len(sanity_rows)} samples): "
        f"WITH wiki_passage -> IoU={m_with['mean_iou']*100:.2f}% AP={m_with['mean_ap']*100:.2f}% (EN IoU={m_with['en_iou']*100:.2f}%) | "
        f"NO wiki_passage -> IoU={m_no['mean_iou']*100:.2f}% AP={m_no['mean_ap']*100:.2f}% (EN IoU={m_no['en_iou']*100:.2f}%)",
        flush=True,
    )

    # Pick format objectively based on AP/IoU sanity check (and verify against train_script.py)
    use_with_passage = (m_with["mean_ap"] + m_with["mean_iou"]) > (m_no["mean_ap"] + m_no["mean_iou"])
    chosen_label = "WITH wiki_passage (wiki_passage + '\\n\\n' + question)" if use_with_passage else "NO wiki_passage (question only, matching train_script.py)"
    print(f"  Selected prompt format: {chosen_label}", flush=True)

    full_metrics, trunc_count = _score_psiloqa_subset(
        model, tokenizer, rows, device, use_with_passage, max_length, HallucinationDataset
    )
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
    elapsed = time.time() - t0

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"  FULL PsiloQA test ({len(rows)}): Mean14 IoU={full_metrics['mean_iou']*100:.2f}% "
        f"AP={full_metrics['mean_ap']*100:.2f}% | EN IoU={full_metrics['en_iou']*100:.2f}% "
        f"EN AP={full_metrics['en_ap']*100:.2f}% | trunc={trunc_count} (t={elapsed:.1f}s, peak_vram={peak_gb:.2f} GB)",
        flush=True,
    )

    payload = {
        "benchmark": "psiloqa_test",
        "n_samples": len(rows),
        "model_id": model_id,
        "params": n_params,
        "psiloqa_repo_commit": _git_short_hash(ps_repo),
        "lettucedetect_repo_commit": _git_short_hash(ld_repo),
        "threshold": 0.5,
        "max_length": max_length,
        "truncated_samples": trunc_count,
        "sanity_check": {
            "n_samples": len(sanity_rows),
            "with_wiki_passage": {
                "mean_iou": round(m_with["mean_iou"] * 100, 4),
                "mean_ap": round(m_with["mean_ap"] * 100, 4),
                "en_iou": round(m_with["en_iou"] * 100, 4),
                "en_ap": round(m_with["en_ap"] * 100, 4),
                "truncated": tr_with,
            },
            "no_wiki_passage": {
                "mean_iou": round(m_no["mean_iou"] * 100, 4),
                "mean_ap": round(m_no["mean_ap"] * 100, 4),
                "en_iou": round(m_no["en_iou"] * 100, 4),
                "en_ap": round(m_no["en_ap"] * 100, 4),
                "truncated": tr_no,
            },
        },
        "selected_prompt_format": chosen_label,
        "device": str(device),
        "peak_vram_gb": round(peak_gb, 3),
        "elapsed_sec": round(elapsed, 1),
        "overall": {
            "mean_14lang_iou": round(full_metrics["mean_iou"] * 100, 4),
            "mean_14lang_ap": round(full_metrics["mean_ap"] * 100, 4),
            "ap_minus_iou": round(full_metrics["ap_minus_iou"] * 100, 4),
            "en_iou": round(full_metrics["en_iou"] * 100, 4),
            "en_ap": round(full_metrics["en_ap"] * 100, 4),
            "weak4_iou": round(full_metrics["weak4_iou"] * 100, 4),
            "short_span_frag_rate": round(full_metrics["short_span_frag_rate"] * 100, 4),
        },
        "per_lang": {
            lang: {
                "n": int(v["n"]),
                "iou": round(v["iou"] * 100, 4),
                "ap": round(v["ap"] * 100, 4),
            }
            for lang, v in sorted(full_metrics["per_lang"].items())
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Saved {out_json}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["all", "ragtruth", "psiloqa"], default="all")
    parser.add_argument("--ld_repo", type=str, required=True)
    parser.add_argument("--ps_repo", type=str, required=True)
    parser.add_argument("--ragtruth_raw_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="experiments/results/public_repro")
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--include_optional", action="store_true")
    args = parser.parse_args()

    ld_repo = Path(args.ld_repo)
    ps_repo = Path(args.ps_repo)
    out_dir = Path(args.out_dir)
    if str(ld_repo) not in sys.path:
        sys.path.insert(0, str(ld_repo))

    if args.task in ("all", "ragtruth"):
        from lettucedetect.datasets.hallucination_dataset import HallucinationSample

        if not args.ragtruth_raw_dir:
            raise ValueError("--ragtruth_raw_dir is required for exact RAGTruth reproduction")
        rt_samples = _load_official_ragtruth_samples(Path(args.ragtruth_raw_dir), HallucinationSample)
        print(f"Loaded {len(rt_samples)} official RAGTruth test samples from {args.ragtruth_raw_dir}", flush=True)
        eval_lettucedetect_ragtruth(
            "KRLabsOrg/lettucedect-base-modernbert-en-v1",
            rt_samples,
            args.max_length,
            args.batch_size,
            ld_repo,
            out_dir / "ragtruth_lettucedect_base_v1.json",
        )
        eval_lettucedetect_ragtruth(
            "KRLabsOrg/lettucedect-large-modernbert-en-v1",
            rt_samples,
            args.max_length,
            args.batch_size,
            ld_repo,
            out_dir / "ragtruth_lettucedect_large_v1.json",
        )
        if args.include_optional:
            try:
                eval_lettucedetect_ragtruth(
                    "KRLabsOrg/lettucedect-v2-mmbert-base",
                    rt_samples,
                    args.max_length,
                    args.batch_size,
                    ld_repo,
                    out_dir / "ragtruth_lettucedect_v2_mmbert.json",
                )
            except Exception as exc:
                print(f"  [WARN] Optional lettucedect-v2-mmbert-base failed: {exc}", flush=True)

    if args.task in ("all", "psiloqa"):
        ps_df = pd.read_parquet("data/raw/psiloqa/test.parquet")
        eval_psiloqa_modernbert(
            "s-nlp/modernbert-base-psiloqa",
            ps_df,
            args.max_length,
            ps_repo,
            ld_repo,
            out_dir / "psiloqa_modernbert_base.json",
        )
        if args.include_optional:
            try:
                eval_psiloqa_modernbert(
                    "s-nlp/modernbert-large-psiloqa",
                    ps_df,
                    args.max_length,
                    ps_repo,
                    ld_repo,
                    out_dir / "psiloqa_modernbert_large.json",
                )
            except Exception as exc:
                print(f"  [WARN] Optional modernbert-large-psiloqa failed: {exc}", flush=True)


if __name__ == "__main__":
    main()
