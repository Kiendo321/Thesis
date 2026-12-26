"""Unit tests for frozen evaluation harness and anti-leakage split manifest."""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.llm_client import GeminiClient
from src.evaluation.metrics import compute_metrics, extract_supported_label, paired_bootstrap_test
from src.evaluation.runner import check_anomalies

ROOT = Path(__file__).resolve().parent.parent


def test_extract_supported_label_xml_and_fallback():
    assert extract_supported_label("<answer>Supported</answer>") == (1, "Supported")
    assert extract_supported_label("<answer> Not Supported </answer>") == (0, "Not Supported")
    assert extract_supported_label("<rationale>looks wrong</rationale><answer>Not Supported</answer>") == (
        0,
        "Not Supported",
    )
    assert extract_supported_label("<rationale>not supported earlier</rationale><answer>Supported</answer>") == (
        1,
        "Supported",
    )
    assert extract_supported_label("The claim is clearly not supported by passage 1.") == (0, "Not Supported")
    assert extract_supported_label("This statement is fully supported.") == (1, "Supported")
    assert extract_supported_label("Unable to decide.") == (None, "PARSE_FAIL")
    assert extract_supported_label("") == (None, "PARSE_FAIL")


def test_compute_metrics_adversarial_imputation():
    y_true = [1, 1, 0, 0]
    y_pred = [1, None, 0, 1]  # None imputed to 0 (wrong)
    langs = ["en", "en", "de", "de"]
    m = compute_metrics(y_true, y_pred, langs)
    assert m["bacc"] == 0.5
    assert m["parse_error_count"] == 1
    assert m["parse_error_rate"] == 0.25
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


def test_paired_bootstrap_test_detects_gain():
    y_true = [1, 0] * 50
    pred_a = [1, 1] * 50  # 0.50 BAcc
    pred_b = [1, 0] * 50  # 1.00 BAcc
    res = paired_bootstrap_test(y_true, pred_a, pred_b, n_resamples=500, seed=42)
    assert res["delta_bacc"] == 0.5
    assert res["p_value_one_sided"] == 0.0
    assert res["ci_95"][0] > 0.4


def test_cache_key_determinism(tmp_path: Path):
    c = GeminiClient(model="gemini-3.1-flash-lite", cache_dir=tmp_path)
    k1 = c.cache_key("sys", "user")
    k2 = c.cache_key("sys", "user")
    k3 = c.cache_key("sys", "user2")
    assert k1 == k2 and k1 != k3


def test_anomaly_watchdog():
    assert check_anomalies({"bacc": 0.78, "parse_error_rate": 0.0, "pred_pos_rate": 0.52}) == []
    assert "HIGH_PARSE_ERROR(0.1000>0.05)" in check_anomalies(
        {"bacc": 0.75, "parse_error_rate": 0.1, "pred_pos_rate": 0.5}
    )
    assert "MAJORITY_CLASS_COLLAPSE(pred_pos_rate=0.9800)" in check_anomalies(
        {"bacc": 0.51, "parse_error_rate": 0.0, "pred_pos_rate": 0.98}
    )


def test_split_manifest_anti_leakage_if_present():
    mpath = ROOT / "data" / "eval" / "split_manifest.json"
    if not mpath.exists():
        return
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert manifest["anti_leakage_verified"] is True

    def load_gids(name: str) -> set[str]:
        p = ROOT / manifest["splits"][name]["path"]
        with p.open("r", encoding="utf-8") as f:
            return {json.loads(line)["group_id"] for line in f if line.strip()}

    mem_exp = load_gids("memerag_dev_explore")
    mem_conf = load_gids("memerag_dev_confirm")
    mem_frz = set(manifest["frozen_official_test_info"]["memerag_frozen_group_ids"])
    assert mem_exp.isdisjoint(mem_conf)
    assert mem_exp.isdisjoint(mem_frz)
    assert mem_conf.isdisjoint(mem_frz)

    sea_exp = load_gids("seahorse_dev_explore")
    sea_conf = load_gids("seahorse_dev_confirm")
    assert sea_exp.isdisjoint(sea_conf)
