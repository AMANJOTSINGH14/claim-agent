"""Content-addressed cache for provider responses.

Key = sha256 of (kind, model, version, input_sha256, extra), where
  version = prompt version + response-schema hash, so changing either invalidates old answers,
  extra   = anything else that changes the answer (locale, condition, market ...).
Each entry stores its metadata and creation time, so a reused answer can always be traced to the
request that produced it (and price retrieval dates survive reuse).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import config, store

ROOT = config.DATA_DIR / "cache"


def schema_hash(schema_dict: dict) -> str:
    return hashlib.sha256(json.dumps(schema_dict, sort_keys=True).encode()).hexdigest()[:10]


def key(kind: str, model: str, version: str, input_sha256: str, extra: dict | None = None) -> str:
    raw = json.dumps({"kind": kind, "model": model, "version": version, "input": input_sha256,
                      "extra": extra or {}}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def _path(kind: str, k: str, root: Path | None = None) -> Path:
    return (root or ROOT) / kind / f"{k}.json"


def get(kind: str, model: str, version: str, input_sha256: str, extra: dict | None = None,
        root: Path | None = None) -> dict | None:
    p = _path(kind, key(kind, model, version, input_sha256, extra), root)
    return store.read_json(p)


def put(kind: str, model: str, version: str, input_sha256: str, response, *, extra: dict | None = None,
        meta: dict | None = None, created_at: str, root: Path | None = None) -> dict:
    entry = {"kind": kind, "model": model, "version": version, "input_sha256": input_sha256,
             "extra": extra or {}, "created_at": created_at, "meta": meta or {}, "response": response}
    p = _path(kind, key(kind, model, version, input_sha256, extra), root)
    store.write_json(p, entry, indent=1)
    return entry
