"""Official MEMERAG prompting baselines (zero_shot, ag, ag_cot) using verbatim templates.

Reference: https://github.com/amazon-science/MEMERAG (Cruz Blandón et al., ACL 2025).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from src.evaluation.llm_client import GeminiClient
from src.evaluation.metrics import extract_supported_label

PROMPT_ROOT = Path(__file__).resolve().parent / "prompts"


class MemeragPromptBaseline:
    """Renders verbatim MEMERAG Jinja2 templates for any unified faithfulness record."""

    def __init__(self, prompt_name: str, max_output_tokens: int = 256, temperature: float = 0.0) -> None:
        self.prompt_name = prompt_name
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        pdir = PROMPT_ROOT / prompt_name
        env = Environment(loader=FileSystemLoader(str(pdir)), autoescape=False)
        self.sys_tmpl = env.get_template("sys_prompt.md")
        self.task_tmpl = env.get_template("task_prompt.md")

    def render_prompts(self, record: dict[str, Any]) -> tuple[str, str]:
        ctx_items = [{"text": p} for p in record["context"]]
        ctx = {
            "query": record.get("query", ""),
            "context": ctx_items,
            "answer_segment": record["claim"],
        }
        return self.sys_tmpl.render(**ctx).strip(), self.task_tmpl.render(**ctx).strip()

    def predict(self, record: dict[str, Any], client: GeminiClient) -> dict[str, Any]:
        sys_p, user_p = self.render_prompts(record)
        resp = client.generate(
            sys_p,
            user_p,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )
        raw = resp.get("text", "")
        pred_label, pred_str = extract_supported_label(raw)
        return {
            "pred_label": pred_label,
            "pred_str": pred_str,
            "raw_output": raw,
            "finish_reason": resp.get("finish_reason", ""),
            "prompt_tokens": resp.get("prompt_tokens", 0),
            "output_tokens": resp.get("output_tokens", 0),
            "n_calls": 1,
            "extra": {"prompt_name": self.prompt_name, "cache_hit": resp.get("cache_hit", False)},
        }
