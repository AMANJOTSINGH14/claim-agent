"""Second, independent reading of each spine from a tight crop (guards against text filled from memory).

The first reader sees a whole shelf tile; the verifier (a DIFFERENT model in the chain) sees only one
numbered crop per spine, with no surrounding context, and transcribes what is visible. Agreement is
measured on normalised words. A spine whose title the verifier does not support is downgraded:
legibility -> "partial", text_verified = False, and its title is not sent to the catalogue.
"""
from __future__ import annotations

import difflib
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
from google.genai import types
from pydantic import BaseModel, Field

from .. import cache, config, gemini, store
from .spines import ShelfReading, to_pixels

PROMPT_VERSION = "verify-v1"
CROP_LONG_SIDE = 480
MAX_CROPS_PER_REQUEST = 24


class CropText(BaseModel):
    n: int = Field(description="crop number")
    text: str = Field(description="every character visible in this crop, exactly as printed; '' if none is readable")


class CropReading(BaseModel):
    crops: list[CropText]


INSTRUCTIONS = """Each image is one numbered crop of a single book spine. For every crop, transcribe only the
characters you can actually see in that crop, exactly as printed, in reading order. Do not use your
knowledge of books or series to complete or correct anything. If nothing is readable, return ''."""


def version() -> str:
    return f"{PROMPT_VERSION}+{cache.schema_hash(CropReading.model_json_schema())}"


def crop(img: np.ndarray, box_2d: list[int], pad: float = 0.08) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = to_pixels(box_2d, w, h)
    px, py = int((x1 - x0) * pad) + 2, int((y1 - y0) * pad) + 2
    c = img[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
    if c.size == 0:
        return np.zeros((8, 8, 3), np.uint8)
    s = CROP_LONG_SIDE / max(c.shape[:2])
    return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def words(t: str | None) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).split() if len(w) > 1 or w.isdigit()]


def support(claimed: str | None, seen: str | None) -> float:
    """Share of the claimed words that the verifier also saw (fuzzy per word, so OCR slips count)."""
    cw, sw = words(claimed), words(seen)
    if not cw:
        return 1.0
    if not sw:
        return 0.0
    hit = sum(1 for w in cw if any(difflib.SequenceMatcher(None, w, s).ratio() >= 0.75 for s in sw))
    return hit / len(cw)


def verify_frame(image: bytes, reading: ShelfReading, *, reader_model: str | list[str] | None, models: list[str] | None = None,
                 usage_log: Path | None = None, refresh: bool = False, allow_model: bool = True,
                 crops_dir: Path | None = None, max_retries: int = 3) -> dict:
    """Return {"results": {index: {...}}, "provenance": [...]} for every spine with any claimed text."""
    img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    readers = {reader_model} if isinstance(reader_model, str) else set(reader_model or [])
    chain = [m for m in (models or config.VISION_MODELS) if m not in readers] or (models or config.VISION_MODELS)
    todo = [(i, s) for i, s in enumerate(reading.spines) if s.visible_text.strip()]
    crops = {i: crop(img, s.box_2d) for i, s in enumerate(reading.spines)}
    if crops_dir is not None:
        crops_dir.mkdir(parents=True, exist_ok=True)
        for i, c in crops.items():
            cv2.imwrite(str(crops_dir / f"{i:03d}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 85])
    seen, prov = {}, []
    for start in range(0, len(todo), MAX_CROPS_PER_REQUEST):
        batch = todo[start:start + MAX_CROPS_PER_REQUEST]
        parts, digest = [], hashlib.sha256()
        for n, (i, _) in enumerate(batch, 1):
            data = cv2.imencode(".jpg", crops[i], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
            digest.update(data)
            parts += [f"Crop {n}:", types.Part.from_bytes(data=data, mime_type="image/jpeg")]
        sha, ver = digest.hexdigest(), version()
        hit = None if refresh else next((e for m in chain if (e := cache.get("verify", m, ver, sha))), None)
        if hit:
            out, prov_entry = CropReading.model_validate(hit["response"]), {"model": hit["model"], "cache": "hit"}
        else:
            if not allow_model:
                raise LookupError("verification not cached and model calls are disabled")
            r = gemini.generate(parts + [INSTRUCTIONS], schema=CropReading, models=chain, usage_log=usage_log,
                                stage=f"verify:{PROMPT_VERSION}", max_retries=max_retries)
            out = r.parsed if isinstance(r.parsed, CropReading) else CropReading.model_validate_json(r.text)
            cache.put("verify", r.model, ver, sha, out.model_dump(mode="json"), created_at=store.now_iso(),
                      meta={"latency_s": r.latency_s, "usage": r.usage, "crops": len(batch)})
            prov_entry = {"model": r.model, "cache": "refresh" if refresh else "fresh", "latency_s": r.latency_s, "usage": r.usage}
        prov.append({**prov_entry, "crops": len(batch)})
        by_n = {c.n: c.text for c in out.crops}
        for n, (i, _) in enumerate(batch, 1):
            seen[i] = by_n.get(n, "")
    results = {}
    for i, s in todo:
        title_support = support(s.title_text or s.visible_text, seen.get(i))
        results[str(i)] = {"verifier_text": seen.get(i, ""), "title_support": round(title_support, 2),
                           "text_support": round(support(s.visible_text, seen.get(i)), 2),
                           "verified": title_support >= 0.6}
    return {"results": results, "provenance": prov, "verifier_models": chain}
