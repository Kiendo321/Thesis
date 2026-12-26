"""CLI script to run a baseline YAML config with optional sanity-check limit."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.baselines.memerag_baselines import MemeragPromptBaseline
from src.evaluation.llm_client import GeminiClient
from src.evaluation.runner import load_split, run_evaluation

ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to YAML config file")
    ap.add_argument("--limit", type=int, default=None, help="Optional per-dataset sample limit (sanity check)")
    ap.add_argument("--splits", nargs="*", default=None, help="Override splits from config")
    ap.add_argument("--datasets", nargs="*", default=None, help="Override datasets from config")
    ap.add_argument("--tag", default="", help="Optional save prefix suffix")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    exp_id = cfg["exp_id"]
    client = GeminiClient(
        model=cfg["model"],
        temperature=float(cfg.get("temperature", 0.0)),
        max_output_tokens=int(cfg.get("max_output_tokens", 256)),
    )
    method = MemeragPromptBaseline(
        prompt_name=cfg["prompt_name"],
        max_output_tokens=int(cfg.get("max_output_tokens", 256)),
        temperature=float(cfg.get("temperature", 0.0)),
    )
    datasets = args.datasets or cfg["datasets"]
    splits = args.splits or cfg["splits"]

    for ds in datasets:
        for sp in splits:
            recs = load_split(ds, sp, limit=args.limit)
            prefix = f"{exp_id}_{ds}_{sp}{args.tag}"
            res = run_evaluation(
                exp_id=exp_id,
                dataset=ds,
                split=sp,
                records=recs,
                predict_fn=method.predict,
                client=client,
                max_workers=int(cfg.get("max_workers", 3)),
                save_prefix=prefix,
                resume=not args.no_resume,
                extra_meta={"config": args.config, "name": cfg["name"], "limit": args.limit},
            )
            m = res["metrics"]
            st = res["client_stats"]
            print(
                f"[{exp_id}] {ds}/{sp}{args.tag} n={m['n']} | BAcc={m['bacc']:.4f} "
                f"F1={m['macro_f1']:.4f} R_sup={m['recall_supported']:.3f} R_not={m['recall_not_supported']:.3f} "
                f"parse_err={m['parse_error_rate']:.3f} | calls={st['api_calls']} hits={st['cache_hits']} "
                f"in_tok={res['total_prompt_tokens']} out_tok={res['total_output_tokens']} "
                f"t={res['elapsed_sec']}s | anom={res['anomalies']}"
            )
            print(f"    per_lang={m['per_lang_bacc']}")


if __name__ == "__main__":
    main()
