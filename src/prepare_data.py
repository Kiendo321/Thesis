"""Immutable data downloader, normalizer, and anti-leakage group-stratified splitter.

Cluster #1 (Multilingual Grounded Faithfulness Evaluation):
- MEMERAG (ACL 2025): https://github.com/amazon-science/MEMERAG
- SEAHORSE (EMNLP 2023): https://huggingface.co/datasets/hgissbkh/seahorse
  (ONLY downloads validation split; test split stays 100% frozen and unread.)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "data" / "eval"
PROMPT_DIR = ROOT / "src" / "baselines" / "prompts"

MEMERAG_BASE = "https://raw.githubusercontent.com/amazon-science/MEMERAG/main"
MEMERAG_LANGS = ["en", "de", "es", "fr", "hi"]
MEMERAG_PROMPTS = ["zero_shot", "cot", "ag", "ag_cot"]
SEAHORSE_VAL_URL = (
    "https://huggingface.co/datasets/hgissbkh/seahorse/resolve/main/"
    "data/validation-00000-of-00001.parquet"
)
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(client: httpx.Client, url: str, dest: Path, headers: dict[str, str] | None = None) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with client.stream("GET", url, headers=headers, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
        tmp.replace(dest)


def download_raw_assets() -> None:
    """Download immutable raw assets into data/raw/."""
    with httpx.Client() as client:
        for lang in MEMERAG_LANGS:
            download_file(
                client,
                f"{MEMERAG_BASE}/data/memerag/{lang}.jsonl",
                RAW_DIR / "memerag" / f"{lang}.jsonl",
            )
        download_file(
            client,
            f"{MEMERAG_BASE}/src/run_benchmark.py",
            RAW_DIR / "memerag" / "official_ref" / "run_benchmark.py",
        )
        download_file(
            client,
            f"{MEMERAG_BASE}/src/utils.py",
            RAW_DIR / "memerag" / "official_ref" / "utils.py",
        )
        for pdir in MEMERAG_PROMPTS:
            for fname in ("sys_prompt.md", "task_prompt.md"):
                ref_dest = RAW_DIR / "memerag" / "official_ref" / "prompts" / pdir / fname
                download_file(client, f"{MEMERAG_BASE}/src/prompts/{pdir}/{fname}", ref_dest)
                if pdir in ("zero_shot", "ag", "ag_cot"):
                    dst = PROMPT_DIR / pdir / fname
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ref_dest, dst)

        hf_headers: dict[str, str] = {}
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            hf_headers["Authorization"] = f"Bearer {hf_token}"
        # IMPORTANT: Only download validation split; test split remains 100% frozen.
        download_file(
            client,
            SEAHORSE_VAL_URL,
            RAW_DIR / "seahorse" / "validation-00000-of-00001.parquet",
            headers=hf_headers,
        )


def normalize_memerag() -> tuple[list[dict[str, Any]], dict[str, int]]:
    records: list[dict[str, Any]] = []
    stats = {"total_queries": 0, "total_sentences": 0, "kept": 0, "filtered_challenging": 0, "filtered_empty": 0}
    for lang in MEMERAG_LANGS:
        path = RAW_DIR / "memerag" / f"{lang}.jsonl"
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                stats["total_queries"] += 1
                qid = str(row["query_id"])
                query = str(row.get("query", "")).strip()
                context = [str(p.get("text", "")).strip() for p in row.get("context", []) if str(p.get("text", "")).strip()]
                for ans in row.get("answer", []):
                    stats["total_sentences"] += 1
                    fact = str(ans.get("factuality", "")).strip()
                    if fact not in ("Supported", "Not Supported"):
                        stats["filtered_challenging"] += 1
                        continue
                    claim = str(ans.get("sentence", "")).strip()
                    if not claim or not context:
                        stats["filtered_empty"] += 1
                        continue
                    sid = ans.get("sentence_id", 0)
                    label = 1 if fact == "Supported" else 0
                    records.append(
                        {
                            "id": f"memerag_{lang}_{qid}_{sid}",
                            "dataset": "memerag",
                            "group_id": f"{lang}::{qid}",
                            "lang": lang,
                            "query": query,
                            "context": context,
                            "claim": claim,
                            "label": label,
                            "label_str": fact,
                            "meta": {
                                "fine_grained_factuality": str(ans.get("fine_grained_factuality", "")).strip(),
                                "relevance": str(ans.get("relevance", "")).strip(),
                                "sentence_id": sid,
                                # Human rationale stored ONLY for dev_explore Error Analysis; never passed to models.
                                "comments": str(ans.get("comments", "")).strip(),
                            },
                        }
                    )
                    stats["kept"] += 1
    return records, stats


def normalize_seahorse_val() -> tuple[list[dict[str, Any]], dict[str, int]]:
    df = pd.read_parquet(RAW_DIR / "seahorse" / "validation-00000-of-00001.parquet")
    records: list[dict[str, Any]] = []
    stats = {"total_rows": len(df), "kept": 0, "filtered_tie_or_na": 0, "filtered_empty": 0}
    for idx, row in df.iterrows():
        attr = row["attribution"]
        if pd.isna(attr) or float(attr) not in (0.0, 1.0):
            stats["filtered_tie_or_na"] += 1
            continue
        text = str(row["text"] or "").strip()
        summary = str(row["summary"] or "").strip()
        lang = str(row["lang"] or "").strip()
        gem_id = str(row["gem_id"] or "").strip()
        model = str(row["model"] or "").strip()
        if not text or not summary or not lang or not gem_id:
            stats["filtered_empty"] += 1
            continue
        label = 1 if float(attr) == 1.0 else 0
        records.append(
            {
                "id": f"seahorse_{lang}_{gem_id}_{model}_{idx}",
                "dataset": "seahorse",
                "group_id": f"{lang}::{gem_id}",
                "lang": lang,
                "query": "",
                "context": [text],
                "claim": summary,
                "label": label,
                "label_str": "Supported" if label == 1 else "Not Supported",
                "meta": {
                    "model": model,
                    "gem_id": gem_id,
                    "comprehensible": None if pd.isna(row.get("comprehensible")) else float(row.get("comprehensible")),
                    "main_ideas": None if pd.isna(row.get("main_ideas")) else float(row.get("main_ideas")),
                },
            }
        )
        stats["kept"] += 1
    return records, stats


def _greedy_balanced_group_select(
    groups: list[tuple[str, list[dict[str, Any]]]],
    target_total: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[tuple[str, list[dict[str, Any]]]]]:
    """Select whole groups to approximate target_total with ~50/50 pos/neg sentence balance."""
    pool = list(groups)
    rng.shuffle(pool)
    selected_groups: list[str] = []
    selected_recs: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    target_pos = target_total / 2.0
    target_neg = target_total / 2.0
    cur_pos = 0
    cur_neg = 0

    def score(g_recs: list[dict[str, Any]]) -> float:
        gp = sum(1 for r in g_recs if r["label"] == 1)
        gn = len(g_recs) - gp
        return abs((cur_pos + gp) - target_pos) + abs((cur_neg + gn) - target_neg)

    while len(selected_recs) < target_total and len(used_idx) < len(pool):
        best_i = None
        best_key = None
        cur_err = abs(cur_pos - target_pos) + abs(cur_neg - target_neg)
        for i, (gid, grecs) in enumerate(pool):
            if i in used_idx:
                continue
            # Avoid overshooting wildly on a single long query
            if len(selected_recs) + len(grecs) > target_total + 4:
                continue
            sc = score(grecs)
            # Small preference for filling deficit toward balanced 50/50
            key = (sc, abs((len(selected_recs) + len(grecs)) - target_total))
            if best_key is None or key < best_key:
                best_key = key
                best_i = i
        if best_i is None:
            break
        # Stop if adding any group increases distance past target cleanly
        if len(selected_recs) >= target_total - 2 and best_key is not None and best_key[0] > cur_err + 1.5:
            break
        used_idx.add(best_i)
        gid, grecs = pool[best_i]
        selected_groups.append(gid)
        selected_recs.extend(grecs)
        cur_pos += sum(1 for r in grecs if r["label"] == 1)
        cur_neg += sum(1 for r in grecs if r["label"] == 0)

    remaining = [pool[i] for i in range(len(pool)) if i not in used_idx]
    return selected_recs, remaining


def split_memerag(records: list[dict[str, Any]], seed: int = SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """50% group-level holdout -> frozen official_test; remaining 50% -> ~150 dev_explore & ~300 dev_confirm."""
    rng = random.Random(seed)
    by_lang: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_lang[r["lang"]][r["group_id"]].append(r)

    dev_explore: list[dict[str, Any]] = []
    dev_confirm: list[dict[str, Any]] = []
    frozen_test_gids: list[str] = []

    for lang in MEMERAG_LANGS:
        groups = sorted(by_lang[lang].items(), key=lambda x: x[0])
        rng.shuffle(groups)
        half = len(groups) // 2
        frozen_part = groups[:half]
        dev_pool = groups[half:]
        frozen_test_gids.extend([gid for gid, _ in frozen_part])

        # Select dev_explore (~30/lang -> ~150 total) then dev_confirm (~60/lang -> ~300 total)
        exp_recs, rem_pool = _greedy_balanced_group_select(dev_pool, target_total=30, rng=rng)
        conf_recs, _ = _greedy_balanced_group_select(rem_pool, target_total=60, rng=rng)
        dev_explore.extend(exp_recs)
        dev_confirm.extend(conf_recs)

    return dev_explore, dev_confirm, sorted(frozen_test_gids)


def split_seahorse(records: list[dict[str, Any]], seed: int = SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """From SEAHORSE validation split ONLY: select 1 summary per unique gem_id, exact 50/50 pos/neg per language.

    - dev_explore: 30/lang x 6 = 180 (15 pos + 15 neg per lang)
    - dev_confirm: 50/lang x 6 = 300 (25 pos + 25 neg per lang)
    Strictly disjoint group_ids (lang::gem_id).
    """
    rng = random.Random(seed)
    by_lang: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_lang[r["lang"]][r["group_id"]].append(r)

    dev_explore: list[dict[str, Any]] = []
    dev_confirm: list[dict[str, Any]] = []

    for lang in sorted(by_lang.keys()):
        gids = sorted(by_lang[lang].keys())
        rng.shuffle(gids)

        pos_pool: list[dict[str, Any]] = []
        neg_pool: list[dict[str, Any]] = []
        used_gids: set[str] = set()

        # Pass 1: allocate groups that have the minority class or assign balanced 1 sample per unique gem_id
        # Sort by number of available labels (prefer single-label groups first to maximize flexibility)
        group_infos = []
        for gid in gids:
            grecs = by_lang[lang][gid]
            pos_recs = [r for r in grecs if r["label"] == 1]
            neg_recs = [r for r in grecs if r["label"] == 0]
            group_infos.append((gid, pos_recs, neg_recs))
        group_infos.sort(key=lambda x: (1 if (x[1] and x[2]) else 0, x[0]))

        for gid, pos_recs, neg_recs in group_infos:
            if gid in used_gids:
                continue
            if len(pos_pool) < 40 and pos_recs and (not neg_recs or len(pos_pool) <= len(neg_pool)):
                pos_pool.append(rng.choice(pos_recs))
                used_gids.add(gid)
            elif len(neg_pool) < 40 and neg_recs:
                neg_pool.append(rng.choice(neg_recs))
                used_gids.add(gid)
            elif len(pos_pool) < 40 and pos_recs:
                pos_pool.append(rng.choice(pos_recs))
                used_gids.add(gid)
            if len(pos_pool) >= 40 and len(neg_pool) >= 40:
                break

        assert len(pos_pool) == 40 and len(neg_pool) == 40, (
            f"SEAHORSE {lang}: insufficient unique groups (pos={len(pos_pool)}, neg={len(neg_pool)})"
        )
        rng.shuffle(pos_pool)
        rng.shuffle(neg_pool)
        dev_explore.extend(pos_pool[:15] + neg_pool[:15])
        dev_confirm.extend(pos_pool[15:40] + neg_pool[15:40])

    # Sort deterministically by id
    dev_explore.sort(key=lambda r: r["id"])
    dev_confirm.sort(key=lambda r: r["id"])
    return dev_explore, dev_confirm


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_lang = defaultdict(Counter)
    for r in records:
        by_lang[r["lang"]][str(r["label"])] += 1
    return {
        "n_records": len(records),
        "n_unique_groups": len({r["group_id"] for r in records}),
        "labels": dict(Counter(str(r["label"]) for r in records)),
        "by_lang": {lang: dict(cnt) for lang, cnt in sorted(by_lang.items())},
    }


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    print("1) Downloading immutable raw datasets...")
    download_raw_assets()

    print("2) Normalizing raw datasets...")
    mem_all, mem_stats = normalize_memerag()
    sea_all, sea_stats = normalize_seahorse_val()
    write_jsonl(PROC_DIR / "memerag_all.jsonl", mem_all)
    write_jsonl(PROC_DIR / "seahorse_val_all.jsonl", sea_all)
    print(f"   MEMERAG: {mem_stats}")
    print(f"   SEAHORSE (val only): {sea_stats}")

    print("3) Building anti-leakage group-stratified splits (seed=42)...")
    mem_exp, mem_conf, mem_frozen_gids = split_memerag(mem_all, seed=SEED)
    sea_exp, sea_conf = split_seahorse(sea_all, seed=SEED)

    # Anti-leakage assertions
    mem_exp_g = {r["group_id"] for r in mem_exp}
    mem_conf_g = {r["group_id"] for r in mem_conf}
    mem_frz_g = set(mem_frozen_gids)
    assert mem_exp_g.isdisjoint(mem_conf_g), "LEAKAGE: MEMERAG explore/confirm group overlap!"
    assert mem_exp_g.isdisjoint(mem_frz_g), "LEAKAGE: MEMERAG explore/test group overlap!"
    assert mem_conf_g.isdisjoint(mem_frz_g), "LEAKAGE: MEMERAG confirm/test group overlap!"

    sea_exp_g = {r["group_id"] for r in sea_exp}
    sea_conf_g = {r["group_id"] for r in sea_conf}
    assert sea_exp_g.isdisjoint(sea_conf_g), "LEAKAGE: SEAHORSE explore/confirm group overlap!"
    assert len(sea_exp_g) == len(sea_exp), "SEAHORSE explore should have 1 summary per gem_id"
    assert len(sea_conf_g) == len(sea_conf), "SEAHORSE confirm should have 1 summary per gem_id"

    outputs = {
        "memerag_dev_explore": (EVAL_DIR / "memerag_dev_explore.jsonl", mem_exp),
        "memerag_dev_confirm": (EVAL_DIR / "memerag_dev_confirm.jsonl", mem_conf),
        "seahorse_dev_explore": (EVAL_DIR / "seahorse_dev_explore.jsonl", sea_exp),
        "seahorse_dev_confirm": (EVAL_DIR / "seahorse_dev_confirm.jsonl", sea_conf),
    }
    for _, (p, recs) in outputs.items():
        write_jsonl(p, recs)

    manifest = {
        "seed": SEED,
        "anti_leakage_verified": True,
        "preprocessing_stats": {"memerag": mem_stats, "seahorse_val": sea_stats},
        "splits": {
            name: {
                "path": str(p.relative_to(ROOT)),
                "sha256": sha256_file(p),
                **summarize_split(recs),
            }
            for name, (p, recs) in outputs.items()
        },
        "frozen_official_test_info": {
            "memerag_frozen_group_count": len(mem_frozen_gids),
            "memerag_frozen_group_ids_sha256": hashlib.sha256(
                "\n".join(mem_frozen_gids).encode("utf-8")
            ).hexdigest(),
            "memerag_frozen_group_ids": mem_frozen_gids,
            "seahorse_frozen_split": "huggingface:hgissbkh/seahorse:test (16,866 rows, NEVER downloaded or read)",
        },
    }
    manifest_path = EVAL_DIR / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("4) Split summary:")
    for name, info in manifest["splits"].items():
        print(f"   {name:24s} n={info['n_records']:3d} groups={info['n_unique_groups']:3d} labels={info['labels']}")
    print(f"   Saved manifest: {manifest_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
