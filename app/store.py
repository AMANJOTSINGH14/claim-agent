"""Sweep persistence: one directory per sweep, state in an atomically written sweep.json.

data/sweeps/<sweep_id>/
  sweep.json          state (frames, books, events, timings, packet status)
  frames/<frame>.jpg  original uploaded bytes, never modified
  packet/             claim_packet.json, report.html, frames/ (copies referenced by the report)
  packet.zip          the downloadable packet
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config

SWEEPS = config.DATA_DIR / "sweeps"
_locks: dict[str, threading.RLock] = {}
_locks_guard = threading.Lock()


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def lock(sweep_id: str) -> threading.RLock:
    with _locks_guard:
        return _locks.setdefault(sweep_id, threading.RLock())


def sweep_dir(sweep_id: str) -> Path:
    if not sweep_id.startswith("sw-") or "/" in sweep_id or "\\" in sweep_id or ".." in sweep_id:
        raise KeyError(sweep_id)
    return SWEEPS / sweep_id


def new_sweep(mode: str, device: str | None) -> tuple[dict, str]:
    """Create a sweep. Returns (state, owner_token). Only the token's hash is stored."""
    sweep_id = f"sw-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
    token = secrets.token_urlsafe(24)
    state = {
        "id": sweep_id, "mode": mode, "created_at": now_iso(), "device": (device or "")[:200] or None,
        "owner_sha256": hashlib.sha256(token.encode()).hexdigest(),
        "country": None, "currency": None, "status": "capturing",
        "frames": [], "books": [], "items": [], "corrections": [], "events": [],
        "timings": {"started_monotonic": time.monotonic()},
        "packet": None,
    }
    d = sweep_dir(sweep_id)
    (d / "frames").mkdir(parents=True, exist_ok=False)
    save(state)
    return state, token


def _retry(fn, attempts: int = 20):
    """Windows refuses os.replace/open while another handle is open (seen 2026-11-19 as a 500 on a
    status poll). In-process access is serialised by the sweep lock; this covers outside readers
    such as antivirus scanners."""
    for i in range(attempts):
        try:
            return fn()
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.025 * (i + 1))


def load(sweep_id: str) -> dict:
    path = sweep_dir(sweep_id) / "sweep.json"
    with lock(sweep_id):
        if not path.exists():
            raise KeyError(sweep_id)
        return json.loads(_retry(lambda: path.read_text(encoding="utf-8")))


def write_json(path: Path, obj, indent: int | None = None) -> None:
    """Write JSON so that a reader never sees half a file: a temporary file unique to this thread, then an atomic
    replace. Stage files are read by other threads while frames are processed in parallel (practice run 7: two
    photos stayed "reading" forever after their inventory rebuild read a result file another thread was writing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, indent=indent, ensure_ascii=False), encoding="utf-8")
    _retry(lambda: os.replace(tmp, path))


def read_json(path: Path, default=None):
    """A stage file, or `default` if it is missing or cannot be parsed (never raises on a damaged file). Windows
    refuses to open a file for an instant while another thread's os.replace swaps it in, so opening is retried."""
    try:
        return json.loads(_retry(lambda: path.read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError):
        return default


def save(state: dict) -> None:
    d = sweep_dir(state["id"])
    tmp = d / "sweep.json.tmp"
    with lock(state["id"]):
        tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
        _retry(lambda: os.replace(tmp, d / "sweep.json"))


def owner_ok(state: dict, token: str | None) -> bool:
    return bool(token) and secrets.compare_digest(state["owner_sha256"], hashlib.sha256(token.encode()).hexdigest())


def event(state: dict, kind: str, **data) -> None:
    state["events"].append({"at": now_iso(), "kind": kind, **data})
    state["events"] = state["events"][-200:]
