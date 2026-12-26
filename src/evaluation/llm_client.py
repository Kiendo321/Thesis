"""Deterministic disk-cached Gemini API client with pacing, retries, and watchdog."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CACHE_DIR = ROOT / "experiments" / "cache"


class BackboneThrottledError(RuntimeError):
    """Raised when consecutive API failures or throughput collapse trigger the watchdog."""


class GeminiClient:
    """Thread-safe Gemini REST client with SHA-256 deterministic disk caching."""

    def __init__(
        self,
        model: str = "gemini-3.1-flash-lite",
        temperature: float = 0.0,
        max_output_tokens: int = 512,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        pace_sec: float = 0.12,
        timeout_sec: float = 45.0,
        max_retries: int = 5,
        max_consecutive_failures: int = 4,
    ) -> None:
        self.provider = "gemini"
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.cache_dir = cache_dir
        self.pace_sec = pace_sec
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.max_consecutive_failures = max_consecutive_failures

        self._api_key = os.environ.get("GEMINI_API_KEY", "")
        self._lock = threading.Lock()
        self._last_call_ts = 0.0
        self._consecutive_failures = 0
        self._start_wall = time.time()
        self.stats = {
            "api_calls": 0,
            "cache_hits": 0,
            "retries": 0,
            "errors": 0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
        }

    def reset_stats(self) -> None:
        with self._lock:
            self._start_wall = time.time()
            self._consecutive_failures = 0
            for k in self.stats:
                self.stats[k] = 0

    def cache_key(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        payload = {
            "provider": self.provider,
            "model": model or self.model,
            "temperature": self.temperature if temperature is None else temperature,
            "max_output_tokens": self.max_output_tokens if max_output_tokens is None else max_output_tokens,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> dict[str, Any]:
        use_model = model or self.model
        use_temp = self.temperature if temperature is None else temperature
        use_max_tok = self.max_output_tokens if max_output_tokens is None else max_output_tokens

        key = self.cache_key(system_prompt, user_prompt, use_model, use_temp, use_max_tok)
        cpath = self._cache_path(key)
        if cpath.exists():
            data = json.loads(cpath.read_text(encoding="utf-8"))
            with self._lock:
                self.stats["cache_hits"] += 1
            data["cache_hit"] = True
            return data

        if not self._api_key:
            raise BackboneThrottledError("GEMINI_API_KEY is missing from environment.")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{use_model}:generateContent"
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": use_temp,
                "maxOutputTokens": use_max_tok,
            },
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        last_err = ""
        for attempt in range(self.max_retries):
            # Polite global pacing across threads
            with self._lock:
                now = time.time()
                wait = self.pace_sec - (now - self._last_call_ts)
                if wait > 0:
                    time.sleep(wait + random.uniform(0.0, 0.05))
                self._last_call_ts = time.time()

            try:
                with httpx.Client(timeout=self.timeout_sec) as client:
                    resp = client.post(
                        url,
                        headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
                        json=body,
                    )
                if resp.status_code == 200:
                    d = resp.json()
                    cand = (d.get("candidates") or [{}])[0]
                    parts = (cand.get("content") or {}).get("parts") or []
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    usage = d.get("usageMetadata") or {}
                    finish_reason = cand.get("finishReason", "")
                    result = {
                        "key": key,
                        "provider": self.provider,
                        "model": use_model,
                        "text": text,
                        "finish_reason": finish_reason,
                        "prompt_tokens": int(usage.get("promptTokenCount") or 0),
                        "output_tokens": int(usage.get("candidatesTokenCount") or 0),
                        "thought_tokens": int(usage.get("thoughtsTokenCount") or 0),
                        "cache_hit": False,
                    }
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cpath.with_suffix(".tmp")
                    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(cpath)

                    with self._lock:
                        self.stats["api_calls"] += 1
                        self.stats["prompt_tokens"] += result["prompt_tokens"]
                        self.stats["output_tokens"] += result["output_tokens"]
                        self.stats["thought_tokens"] += result["thought_tokens"]
                        self._consecutive_failures = 0
                    return result

                last_err = f"HTTP {resp.status_code}: {resp.text[:160]}"
                if resp.status_code in (401, 402, 403):
                    break
                if resp.status_code in (429, 500, 502, 503, 504):
                    with self._lock:
                        self.stats["retries"] += 1
                    sleep_s = min(32.0, (2.0 ** (attempt + 1)) + random.uniform(0.1, 0.8))
                    time.sleep(sleep_s)
                    continue
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                with self._lock:
                    self.stats["retries"] += 1
                sleep_s = min(32.0, (2.0 ** (attempt + 1)) + random.uniform(0.1, 0.8))
                time.sleep(sleep_s)

        with self._lock:
            self.stats["errors"] += 1
            self._consecutive_failures += 1
            consec = self._consecutive_failures

        if consec >= self.max_consecutive_failures:
            raise BackboneThrottledError(
                f"Watchdog triggered: {consec} consecutive failures on {use_model}. Last error: {last_err}"
            )
        return {
            "key": key,
            "provider": self.provider,
            "model": use_model,
            "text": "",
            "finish_reason": f"ERROR:{last_err[:120]}",
            "prompt_tokens": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
            "cache_hit": False,
        }
