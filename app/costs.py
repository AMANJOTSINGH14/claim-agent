"""Cost per sweep: actual charge (free tier = 0) and a PAID-EQUIVALENT estimate from logged usage.

Paid Tier standard prices, USD, read from https://aistudio.google.com/docs/pricing on 2026-11-19:
  gemini-3.1-flash-lite  $0.25 / 1M input tokens (text/image/video), $1.50 / 1M output
  gemini-3.5-flash-lite  $0.30 / 1M input, $2.50 / 1M output
  gemini-3.8-live        audio in $0.005/min, image/video in $0.002/min, audio out $0.018/min
                         (token prices: text in $0.75, audio in $3.00, image/video in $1.00, text out $4.50, audio out $12.00 per 1M)
Models without a recorded price are listed as unknown, never guessed.
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PRICES_AS_OF = "2026-11-19"
TOKEN_PRICES = {"gemini-3.1-flash-lite": (Decimal("0.25"), Decimal("1.50")),
                "gemini-3.5-flash-lite": (Decimal("0.30"), Decimal("2.50"))}
LIVE_PER_MIN = {"audio_in": Decimal("0.005"), "video_in": Decimal("0.002"), "audio_out": Decimal("0.018")}
M = Decimal(1_000_000)


def sweep_cost(sweep_dir: Path, live: dict | None) -> dict:
    by_model, unknown = {}, set()
    usage = sweep_dir / "usage.jsonl"
    for line in (usage.read_text(encoding="utf-8").splitlines() if usage.exists() else []):
        e = json.loads(line)
        if e.get("stage") == "live" or e.get("outcome") != "ok":
            continue
        m, u = e["model"], e.get("usage") or {}
        agg = by_model.setdefault(m, {"requests": 0, "input_tokens": 0, "output_tokens": 0})
        agg["requests"] += 1
        agg["input_tokens"] += u.get("prompt") or 0
        agg["output_tokens"] += (u.get("response") or 0) + (u.get("thoughts") or 0)
    total, lines = Decimal(0), []
    for m, a in by_model.items():
        if m not in TOKEN_PRICES:
            unknown.add(m)
            lines.append({"model": m, **a, "usd": None})
            continue
        pi, po = TOKEN_PRICES[m]
        usd = Decimal(a["input_tokens"]) / M * pi + Decimal(a["output_tokens"]) / M * po
        total += usd
        lines.append({"model": m, **a, "usd": str(usd.quantize(Decimal("0.0001"), ROUND_HALF_UP))})
    if live:
        calls = live.get("calls") or [{"stats": live.get("stats") or {}}]
        s = {k: sum((c.get("stats") or {}).get(k, 0) for c in calls) for k in ("audio_bytes_in", "frames_sent", "audio_bytes_out")}
        minutes = {"audio_in": Decimal(s["audio_bytes_in"]) / 32000 / 60, "video_in": Decimal(s["frames_sent"]) / 60,
                   "audio_out": Decimal(s["audio_bytes_out"]) / 48000 / 60}
        usd = sum(minutes[k] * LIVE_PER_MIN[k] for k in minutes)
        total += usd
        lines.append({"model": "gemini-3.8-live", "minutes": {k: str(v.quantize(Decimal("0.01"))) for k, v in minutes.items()},
                      "usd": str(usd.quantize(Decimal("0.0001"), ROUND_HALF_UP))})
    return {"actual_charge": "USD 0.00 (free tier; billing not enabled)",
            "paid_equivalent_usd": str(total.quantize(Decimal("0.0001"), ROUND_HALF_UP)),
            "prices_as_of": PRICES_AS_OF, "price_source": "https://aistudio.google.com/docs/pricing (Paid Tier, Standard)",
            "breakdown": lines, "unknown_price_models": sorted(unknown),
            "note": "estimate from logged successful requests; retries that failed are not billed on the paid tier and are excluded"}
