"""Data preparation, zero-leakage splitting, EDA, and tokenization for CrossSpan-mmBERT.

Creates deterministic (seed=42) pilot/dev/full JSONL splits under `data/eval/span_detection/`:
- PsiloQA:
  * `psiloqa_train_pilot.jsonl`: 5% stratified across 14 langs from official `train` (~3,190 rows)
  * `psiloqa_dev_eval.jsonl`: 25% stratified across 14 langs from official `validation` (~840 rows, >=40/lang)
  * Official `test` (2,897 rows) strictly untouched.
- RAGTruth:
  * Group official `train` by `source_hash = sha256(f"{task_type}||{context}")`
  * Stratify sources by `task_type` (QA, Data2txt, Summary)
  * `ragtruth_train_pilot.jsonl`: 10% of sources (~1,500 rows)
  * `ragtruth_dev_eval.jsonl`: disjoint 10% of sources (~1,500 rows)
  * Official `test` (2,700 rows) strictly untouched.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


RAW_DIR = Path("data/raw")
EVAL_DIR = Path("data/eval/span_detection")
EDA_PATH = Path("experiments/results/span_eda_summary.json")


def _parse_psiloqa_spans(labels: Any, answer_len: int) -> list[list[int]]:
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


def _parse_ragtruth_spans(hl_raw: Any, answer_len: int) -> tuple[list[list[int]], list[str]]:
    spans: list[list[int]] = []
    types: list[str] = []
    if hl_raw is None:
        return spans, types
    parsed = json.loads(hl_raw) if isinstance(hl_raw, str) else hl_raw
    if not isinstance(parsed, list):
        return spans, types
    for item in parsed:
        if not isinstance(item, dict) or "start" not in item or "end" not in item:
            continue
        s = max(0, min(answer_len, int(item["start"])))
        e = max(0, min(answer_len, int(item["end"])))
        if e > s:
            spans.append([s, e])
            types.append(str(item.get("label_type", "Unknown")))
    return spans, types


def _normalize_psiloqa_row(row: dict[str, Any]) -> dict[str, Any]:
    ans = str(row.get("llm_answer") or "")
    spans = _parse_psiloqa_spans(row.get("labels"), len(ans))
    return {
        "id": str(row.get("id", "")),
        "dataset": "psiloqa",
        "lang": str(row.get("lang", "en")),
        "task_type": "QA",
        "context": str(row.get("wiki_passage") or ""),
        "question": str(row.get("question") or ""),
        "answer": ans,
        "answer_len": len(ans),
        "context_len": len(str(row.get("wiki_passage") or "")),
        "gold_spans": spans,
        "gold_span_types": ["Hallucination"] * len(spans),
        "has_hallu": int(len(spans) > 0),
        "source_hash": hashlib.sha256(
            f"{row.get('lang', '')}||{row.get('wiki_url', '')}||{str(row.get('wiki_passage') or '')[:300]}".encode("utf-8")
        ).hexdigest()[:16],
    }


def _normalize_ragtruth_row(row: dict[str, Any]) -> dict[str, Any]:
    ctx = str(row.get("context") or "")
    task = str(row.get("task_type") or "Unknown")
    ans = str(row.get("output") or "")
    spans, types = _parse_ragtruth_spans(row.get("hallucination_labels"), len(ans))
    return {
        "id": str(row.get("id", "")),
        "dataset": "ragtruth",
        "lang": "en",
        "task_type": task,
        "context": ctx,
        "question": str(row.get("query") or ""),
        "answer": ans,
        "answer_len": len(ans),
        "context_len": len(ctx),
        "gold_spans": spans,
        "gold_span_types": types,
        "has_hallu": int(len(spans) > 0),
        "source_hash": hashlib.sha256(f"{task}||{ctx}".encode("utf-8")).hexdigest()[:16],
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _summarize_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    total_chars = sum(r["answer_len"] for r in rows)
    pos_chars = 0
    span_lens = []
    type_counts: Counter[str] = Counter()
    for r in rows:
        covered = set()
        for sp, st in zip(r["gold_spans"], r["gold_span_types"]):
            s, e = sp[0], sp[1]
            span_lens.append(e - s)
            type_counts[st] += 1
            covered.update(range(s, e))
        pos_chars += len(covered)
    ctx_lens = [r["context_len"] for r in rows]
    ans_lens = [r["answer_len"] for r in rows]
    return {
        "n": len(rows),
        "has_hallu_rate": round(sum(r["has_hallu"] for r in rows) / len(rows), 4),
        "pos_char_rate": round(pos_chars / max(1, total_chars), 4),
        "n_spans": len(span_lens),
        "span_char_len_median": float(np.median(span_lens)) if span_lens else 0.0,
        "ctx_char_len_mean": round(float(np.mean(ctx_lens)), 1),
        "ctx_char_len_p95": round(float(np.percentile(ctx_lens, 95)), 1),
        "ans_char_len_mean": round(float(np.mean(ans_lens)), 1),
        "lang_counts": dict(sorted(Counter(r["lang"] for r in rows).items())),
        "task_counts": dict(sorted(Counter(r["task_type"] for r in rows).items())),
        "span_type_counts": dict(type_counts.most_common()),
        "unique_sources": len({r["source_hash"] for r in rows}),
    }


def prepare_splits(seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # --- PsiloQA ---
    ps_train_df = pd.read_parquet(RAW_DIR / "psiloqa" / "train.parquet")
    ps_val_df = pd.read_parquet(RAW_DIR / "psiloqa" / "validation.parquet")

    ps_train_all = [_normalize_psiloqa_row(r) for r in ps_train_df.to_dict(orient="records")]
    ps_val_all = [_normalize_psiloqa_row(r) for r in ps_val_df.to_dict(orient="records")]

    by_lang_tr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ps_train_all:
        by_lang_tr[r["lang"]].append(r)
    ps_train_pilot: list[dict[str, Any]] = []
    for lang in sorted(by_lang_tr.keys()):
        items = list(by_lang_tr[lang])
        rng.shuffle(items)
        k = max(50, int(round(0.05 * len(items))))
        ps_train_pilot.extend(items[:k])

    by_lang_va: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ps_val_all:
        by_lang_va[r["lang"]].append(r)
    ps_dev_eval: list[dict[str, Any]] = []
    for lang in sorted(by_lang_va.keys()):
        items = list(by_lang_va[lang])
        rng.shuffle(items)
        k = min(len(items), max(40, int(round(0.25 * len(items)))))
        ps_dev_eval.extend(items[:k])

    # Verify zero ID overlap
    assert len({r["id"] for r in ps_train_pilot} & {r["id"] for r in ps_dev_eval}) == 0

    _write_jsonl(EVAL_DIR / "psiloqa_train_pilot.jsonl", ps_train_pilot)
    _write_jsonl(EVAL_DIR / "psiloqa_dev_eval.jsonl", ps_dev_eval)

    # --- RAGTruth (source-grouped zero-leakage split) ---
    rt_train_df = pd.read_parquet(RAW_DIR / "ragtruth" / "train.parquet")
    rt_train_all = [_normalize_ragtruth_row(r) for r in rt_train_df.to_dict(orient="records")]

    by_task_sources: dict[str, list[str]] = defaultdict(list)
    seen_src: set[tuple[str, str]] = set()
    for r in rt_train_all:
        key = (r["task_type"], r["source_hash"])
        if key not in seen_src:
            seen_src.add(key)
            by_task_sources[r["task_type"]].append(r["source_hash"])

    rt_train_pilot_srcs: set[str] = set()
    rt_dev_eval_srcs: set[str] = set()
    rt_full_dev_srcs: set[str] = set()
    for task in sorted(by_task_sources.keys()):
        srcs = list(by_task_sources[task])
        rng.shuffle(srcs)
        n_10 = max(1, int(round(0.10 * len(srcs))))
        rt_dev_eval_srcs.update(srcs[:n_10])
        rt_full_dev_srcs.update(srcs[:n_10])
        rt_train_pilot_srcs.update(srcs[n_10 : 2 * n_10])

    assert len(rt_train_pilot_srcs & rt_dev_eval_srcs) == 0, "RAGTruth source leakage!"

    rt_train_pilot = [r for r in rt_train_all if r["source_hash"] in rt_train_pilot_srcs]
    rt_dev_eval = [r for r in rt_train_all if r["source_hash"] in rt_dev_eval_srcs]
    rt_train_full_inner = [r for r in rt_train_all if r["source_hash"] not in rt_full_dev_srcs]

    _write_jsonl(EVAL_DIR / "ragtruth_train_pilot.jsonl", rt_train_pilot)
    _write_jsonl(EVAL_DIR / "ragtruth_dev_eval.jsonl", rt_dev_eval)
    # Also save source-grouped split manifest for Colab Full training
    manifest = {
        "seed": seed,
        "psiloqa": {
            "official_train_rows": len(ps_train_all),
            "official_val_rows": len(ps_val_all),
            "pilot_train_rows": len(ps_train_pilot),
            "pilot_dev_rows": len(ps_dev_eval),
        },
        "ragtruth": {
            "official_train_rows": len(rt_train_all),
            "full_inner_train_rows": len(rt_train_full_inner),
            "full_dev_rows": len(rt_dev_eval),
            "pilot_train_rows": len(rt_train_pilot),
            "pilot_dev_rows": len(rt_dev_eval),
            "dev_source_hashes": sorted(rt_full_dev_srcs),
            "zero_source_overlap_verified": True,
        },
    }
    (EVAL_DIR / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    eda = {
        "psiloqa_train_pilot": _summarize_records(ps_train_pilot),
        "psiloqa_dev_eval": _summarize_records(ps_dev_eval),
        "ragtruth_train_pilot": _summarize_records(rt_train_pilot),
        "ragtruth_dev_eval": _summarize_records(rt_dev_eval),
        "ragtruth_train_full_stats": _summarize_records(rt_train_all),
        "psiloqa_train_full_stats": _summarize_records(ps_train_all),
    }
    EDA_PATH.parent.mkdir(parents=True, exist_ok=True)
    EDA_PATH.write_text(json.dumps(eda, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print("\nPos char rate check:")
    for k, v in eda.items():
        print(f"  {k}: n={v['n']} has_hallu={v['has_hallu_rate']} pos_char={v['pos_char_rate']} ctx_mean={v['ctx_char_len_mean']}")
    return eda


def compute_word_groups(answer_text: str, offsets: list[tuple[int, int]]) -> list[int]:
    """Assign consecutive subword tokens sharing a whitespace-delimited word the same ID.

    Handles CJK/no-space scripts safely by keeping each token as its own group when
    no whitespace boundary separates tokens or when token is CJK ideograph.
    """
    groups: list[int] = []
    cur_gid = -1
    prev_end = -1
    for (s, e) in offsets:
        if e <= s:
            groups.append(-1)
            continue
        seg = answer_text[s:e]
        # Treat CJK characters as standalone word units to avoid merging whole sentences
        is_cjk = any("\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff" for ch in seg)
        if is_cjk or prev_end < 0 or s > prev_end or any(ch.isspace() for ch in answer_text[prev_end:s]):
            cur_gid += 1
        elif seg[:1].isspace():
            cur_gid += 1
        groups.append(cur_gid)
        prev_end = e
    return groups


class SpanDetectionDataset(Dataset):
    """Packs [CLS] Context [SEP] Question [SEP] Answer [SEP] preserving full Answer."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 1536,
        max_answer_len: int = 512,
        biaffine_max_width: int = 32,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_answer_len = max_answer_len
        self.biaffine_max_width = biaffine_max_width
        self.cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
        self.sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        ans_text = rec["answer"]
        q_text = rec["question"]
        ctx_text = rec["context"]

        ans_enc = self.tokenizer(
            ans_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_answer_len,
        )
        ans_ids = ans_enc["input_ids"]
        ans_offsets = [(int(s), int(e)) for s, e in ans_enc["offset_mapping"]]

        q_ids = self.tokenizer(
            q_text,
            add_special_tokens=False,
            truncation=True,
            max_length=128,
        )["input_ids"]

        # Allocate remaining budget to Context (4 special tokens: CLS + 3 SEP)
        ctx_budget = max(32, self.max_length - 4 - len(q_ids) - len(ans_ids))
        ctx_ids = self.tokenizer(
            ctx_text,
            add_special_tokens=False,
            truncation=True,
            max_length=ctx_budget,
        )["input_ids"]

        input_ids = [self.cls_id] + ctx_ids + [self.sep_id] + q_ids + [self.sep_id] + ans_ids + [self.sep_id]
        role_ids = (
            [0]
            + [0] * len(ctx_ids)
            + [0]
            + [1] * len(q_ids)
            + [1]
            + [2] * len(ans_ids)
            + [2]
        )
        ans_start_pos = 1 + len(ctx_ids) + 1 + len(q_ids) + 1
        ans_gather_idx = list(range(ans_start_pos, ans_start_pos + len(ans_ids)))

        # Build token labels from character spans (>0 char overlap = positive)
        ans_len = len(ans_text)
        char_gold = np.zeros(ans_len, dtype=bool)
        for sp in rec["gold_spans"]:
            s = max(0, min(ans_len, int(sp[0])))
            e = max(0, min(ans_len, int(sp[1])))
            if e > s:
                char_gold[s:e] = True

        tok_labels = []
        for s, e in ans_offsets:
            sc = max(0, min(ans_len, s))
            ec = max(0, min(ans_len, e))
            if ec > sc and char_gold[sc:ec].any():
                tok_labels.append(1.0)
            else:
                tok_labels.append(0.0)

        # Build bounded-width biaffine positive pairs from contiguous positive token runs
        span_pairs: list[tuple[int, int]] = []
        n_a = len(tok_labels)
        i = 0
        while i < n_a:
            if tok_labels[i] > 0.5:
                j = i
                while j + 1 < n_a and tok_labels[j + 1] > 0.5:
                    j += 1
                width = j - i
                if width < self.biaffine_max_width:
                    span_pairs.append((i, width))
                else:
                    # Cover long runs with non-overlapping bounded chunks
                    pos = i
                    while pos <= j:
                        w_chunk = min(self.biaffine_max_width - 1, j - pos)
                        span_pairs.append((pos, w_chunk))
                        pos += w_chunk + 1
                i = j + 1
            else:
                i += 1

        word_groups = compute_word_groups(ans_text, ans_offsets)

        return {
            "index": idx,
            "input_ids": input_ids,
            "role_ids": role_ids,
            "ans_gather_idx": ans_gather_idx,
            "ans_offsets": ans_offsets,
            "word_groups": word_groups,
            "tok_labels": tok_labels,
            "span_pairs": span_pairs,
            "resp_label": float(rec["has_hallu"]),
        }


def make_collate_fn(pad_token_id: int, biaffine_max_width: int = 32):
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        bsz = len(batch)
        max_seq = max(len(x["input_ids"]) for x in batch)
        max_ans = max(max(1, len(x["ans_gather_idx"])) for x in batch)

        input_ids = torch.full((bsz, max_seq), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_seq), dtype=torch.long)
        role_ids = torch.full((bsz, max_seq), 3, dtype=torch.long)
        ans_gather_idx = torch.zeros((bsz, max_ans), dtype=torch.long)
        ans_gather_mask = torch.zeros((bsz, max_ans), dtype=torch.bool)
        word_group_ids = torch.full((bsz, max_ans), -1, dtype=torch.long)
        tok_labels = torch.zeros((bsz, max_ans), dtype=torch.float32)
        span_labels = torch.zeros((bsz, max_ans, biaffine_max_width), dtype=torch.float32)
        resp_labels = torch.zeros((bsz,), dtype=torch.float32)

        indices = []
        offsets_list = []
        for b, item in enumerate(batch):
            indices.append(item["index"])
            offsets_list.append(item["ans_offsets"])
            sl = len(item["input_ids"])
            input_ids[b, :sl] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[b, :sl] = 1
            role_ids[b, :sl] = torch.tensor(item["role_ids"], dtype=torch.long)

            al = len(item["ans_gather_idx"])
            if al > 0:
                ans_gather_idx[b, :al] = torch.tensor(item["ans_gather_idx"], dtype=torch.long)
                ans_gather_mask[b, :al] = True
                word_group_ids[b, :al] = torch.tensor(item["word_groups"], dtype=torch.long)
                tok_labels[b, :al] = torch.tensor(item["tok_labels"], dtype=torch.float32)
            for s_i, w_k in item["span_pairs"]:
                if 0 <= s_i < max_ans and 0 <= w_k < biaffine_max_width:
                    span_labels[b, s_i, w_k] = 1.0
            resp_labels[b] = item["resp_label"]

        return {
            "indices": indices,
            "offsets_list": offsets_list,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "role_ids": role_ids,
            "ans_gather_idx": ans_gather_idx,
            "ans_gather_mask": ans_gather_mask,
            "word_group_ids": word_group_ids,
            "token_labels": tok_labels,
            "span_labels": span_labels,
            "resp_labels": resp_labels,
        }

    return collate_fn


def load_dataset_split(dataset_name: str, split: str, mode: str = "pilot") -> list[dict[str, Any]]:
    """Load normalized records for pilot or full runs."""
    if mode == "pilot":
        if dataset_name == "psiloqa":
            fn = "psiloqa_train_pilot.jsonl" if split == "train" else "psiloqa_dev_eval.jsonl"
        elif dataset_name == "ragtruth":
            fn = "ragtruth_train_pilot.jsonl" if split == "train" else "ragtruth_dev_eval.jsonl"
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        return load_jsonl(EVAL_DIR / fn)

    if mode == "full":
        if dataset_name == "psiloqa":
            p = RAW_DIR / "psiloqa" / f"{split}.parquet"
            df = pd.read_parquet(p)
            return [_normalize_psiloqa_row(r) for r in df.to_dict(orient="records")]
        if dataset_name == "ragtruth":
            if split == "test":
                df = pd.read_parquet(RAW_DIR / "ragtruth" / "test.parquet")
                return [_normalize_ragtruth_row(r) for r in df.to_dict(orient="records")]
            manifest = json.loads((EVAL_DIR / "split_manifest.json").read_text(encoding="utf-8"))
            dev_hashes = set(manifest["ragtruth"]["dev_source_hashes"])
            df = pd.read_parquet(RAW_DIR / "ragtruth" / "train.parquet")
            rows = [_normalize_ragtruth_row(r) for r in df.to_dict(orient="records")]
            if split == "train":
                return [r for r in rows if r["source_hash"] not in dev_hashes]
            return [r for r in rows if r["source_hash"] in dev_hashes]
        raise ValueError(f"Unknown dataset: {dataset_name}")
    raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    prepare_splits(seed=42)
