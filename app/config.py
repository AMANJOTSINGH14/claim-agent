"""Runtime settings, read once from the environment (and the git-ignored .env)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _list(name: str, default: str) -> list[str]:
    return [m.strip() for m in os.getenv(name, default).split(",") if m.strip()]


LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")
# First model is preferred; the rest are tried in order when it is rate-limited or overloaded.
VISION_MODELS = list(dict.fromkeys(
    [os.getenv("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite").strip()]
    + _list("GEMINI_VISION_FALLBACKS", "gemini-3.1-flash-lite,gemini-3.8-flash")))

# Client-side requests-per-minute caps, kept below the free-tier limits seen in AI Studio
# on 2026-11-19 (3.8 Flash: 5 RPM / 20 RPD; 3.5 and 3.1 Flash Lite: 15 RPM / 500 RPD each).
RPM_CAPS = {"gemini-3.8-flash": 4, "gemini-3.5-flash-lite": 12, "gemini-3.1-flash-lite": 12}
DEFAULT_RPM_CAP = 4
# During a live walk a failing request gets one retry, then the next model (instead of 5/15/45 s backoff):
# free-tier 503s often take 15-60 s to arrive (rehearsal, 2026-11-19), and the claimant is waiting.
CAPTURE_MAX_RETRIES = 1
# Models that may take overflow work when the preferred one is at its RPM cap (high daily quota only;
# 3.8 Flash has 20 requests/day and is kept as a last-resort fallback). Spine READING never spills:
# it stays on the primary reader chosen in Step 1.2 (3.5 Flash Lite invented a title there).
SPILL_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]

DATA_DIR = Path(os.getenv("LCCA_DATA_DIR", ROOT / "data"))
