"""One place for every non-Live Gemini request.

- per-model sliding-window throttle (free tier: requests per minute)
- retry with backoff on 429 / 503, then fall back to the next model in the chain
- one JSON line per attempt in a usage log (model, latency, tokens, outcome)
The API key is read by the SDK from GOOGLE_API_KEY and is never logged.
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors, types

from . import config

_client: genai.Client | None = None
_lock = threading.Lock()
_windows: dict[str, deque] = defaultdict(deque)
_exhausted: dict[str, str] = {}      # model -> local date its DAILY quota ran out (skipped until the next day)

RETRYABLE = {429, 500, 503, 504}
REQUEST_TIMEOUT_MS = 90_000   # fail fast instead of waiting >2 min for a 503


def client() -> genai.Client:
    """SDK-level retries are disabled (the SDK default is 5 attempts with backoff), so the retry,
    fallback and usage accounting below are the only ones and every attempt is logged."""
    global _client
    if _client is None:
        _client = genai.Client(http_options=types.HttpOptions(
            timeout=REQUEST_TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1)))
    return _client


def _throttle(model: str) -> float:
    """Block until a request to `model` fits under its RPM cap. Returns seconds waited."""
    cap = config.RPM_CAPS.get(model, config.DEFAULT_RPM_CAP)
    waited = 0.0
    while True:
        with _lock:
            now = time.monotonic()
            window = _windows[model]
            while window and now - window[0] >= 60:
                window.popleft()
            if len(window) < cap:
                window.append(now)
                return waited
            pause = 60 - (now - window[0]) + 0.05
        time.sleep(pause)
        waited += pause


def _has_slot(model: str) -> bool:
    cap = config.RPM_CAPS.get(model, config.DEFAULT_RPM_CAP)
    with _lock:
        now = time.monotonic()
        return sum(1 for t in _windows[model] if now - t < 60) < cap


def _daily_quota(e: Exception) -> bool:
    """A 429 for the per-day quota will not clear with a 5-45 s backoff: move to the next model at once."""
    text = str(e)
    return "PerDay" in text or "per day" in text.lower() or "RequestsPerDay" in text


def _order(models: list[str], spill: bool) -> list[str]:
    today = time.strftime("%Y-%m-%d")
    live = [m for m in models if _exhausted.get(m) != today] or list(models)
    if spill and live and not _has_slot(live[0]):
        free = next((m for m in live[1:] if m in config.SPILL_MODELS and _has_slot(m)), None)
        if free:
            live = [free] + [m for m in live if m != free]
    return live


@dataclass
class Result:
    model: str
    text: str
    parsed: Any
    latency_s: float
    usage: dict
    attempts: list = field(default_factory=list)


class AllModelsFailed(RuntimeError):
    def __init__(self, attempts: list):
        super().__init__(f"all models failed: {[a['outcome'] for a in attempts]}")
        self.attempts = attempts


def generate(contents: list, *, schema: Any = None, models: list[str] | None = None,
             usage_log: Path | None = None, stage: str = "", max_retries: int = 3,
             temperature: float = 0.0, spill: bool = False) -> Result:
    """Call generate_content on the first model that succeeds. spill=True: when the preferred model is at its
    RPM cap, start with another high-quota model that has room instead of waiting (overflow work only)."""
    cfg = types.GenerateContentConfig(temperature=temperature)
    if schema is not None:
        cfg.response_mime_type = "application/json"
        cfg.response_schema = schema
    attempts: list[dict] = []
    for model in _order(list(models or config.VISION_MODELS), spill):
        for attempt in range(max_retries + 1):
            waited = _throttle(model)
            t0 = time.monotonic()
            entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "stage": stage, "model": model,
                     "attempt": attempt, "throttle_wait_s": round(waited, 2)}
            try:
                resp = client().models.generate_content(model=model, contents=contents, config=cfg)
            except Exception as e:  # APIError, or an httpx timeout from REQUEST_TIMEOUT_MS
                code = e.code if isinstance(e, errors.APIError) else 504
                status = e.status if isinstance(e, errors.APIError) else f"TIMEOUT ({type(e).__name__})"
                entry.update(outcome=f"{code} {status}", latency_s=round(time.monotonic() - t0, 2))
                attempts.append(entry); _log(usage_log, entry)
                if code == 429 and _daily_quota(e):
                    _exhausted[model] = time.strftime("%Y-%m-%d")
                    break
                if code in RETRYABLE and attempt < max_retries:
                    time.sleep(min(45, 5 * 3 ** attempt))  # 5 s, 15 s, 45 s
                    continue
                break  # non-retryable, or retries exhausted: next model
            u = resp.usage_metadata
            usage = {"prompt": getattr(u, "prompt_token_count", None),
                     "response": getattr(u, "candidates_token_count", None),
                     "thoughts": getattr(u, "thoughts_token_count", None),
                     "total": getattr(u, "total_token_count", None)}
            entry.update(outcome="ok", latency_s=round(time.monotonic() - t0, 2), usage=usage)
            attempts.append(entry); _log(usage_log, entry)
            parsed = resp.parsed if schema is not None else None
            return Result(model=model, text=resp.text or "", parsed=parsed,
                          latency_s=entry["latency_s"], usage=usage, attempts=attempts)
    raise AllModelsFailed(attempts)


def _log(path: Path | None, entry: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
