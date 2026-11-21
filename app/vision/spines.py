"""Read book spines in one shelf image, preserving only what is visibly printed.

Coordinates: `box_2d` is [ymin, xmin, ymax, xmax] normalised to 0-1000 of the FULL image,
Gemini's native box format. `to_pixels()` converts to pixel (x0, y0, x1, y1).

Wide images are split into overlapping vertical tiles; each tile is read separately (smaller
responses: one request for ~60 books with full fields timed out with 503s on 2026-11-19),
then boxes are mapped back to the full image and duplicates in the overlaps are dropped.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from enum import Enum
from pathlib import Path

import cv2
import numpy as np
from google.genai import types
from pydantic import BaseModel, Field

from .. import gemini

PROMPT_VERSION = "spines-v3"
# Readings made before the binding observation was added stay valid transcriptions: reused, with binding "unclear".
EARLIER_VERSIONS = ("spines-v2+04aa2d7af9",)


class BookPose(str, Enum):
    upright = "upright"
    leaning = "leaning"
    horizontal = "horizontal"          # lying flat, usually in a stack


class Legibility(str, Enum):
    legible = "legible"                # whole title readable
    partial = "partial"                # some characters readable
    illegible = "illegible"            # a physical book, no readable text


class Binding(str, Enum):
    leather_like = "leather_like"
    hardcover = "hardcover"
    paperback = "paperback"
    unclear = "unclear"


class Spine(BaseModel):
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] of this one spine, 0-1000")
    pose: BookPose
    legibility: Legibility
    visible_text: str = Field(description="all characters printed on the spine that you can see, in reading order, exactly as printed; '' if none")
    title_text: str | None = Field(description="title part of visible_text, verbatim; null if not visible")
    author_text: str | None = Field(description="author as printed; null if not visible")
    publisher_text: str | None = Field(description="publisher/imprint as printed; null if not visible")
    edition_cues: list[str] = Field(description="visible edition/rarity cues e.g. 'First Edition', 'Signed', a series number; [] if none")
    binding: Binding = Field(default=Binding.unclear, description="binding type as SEEN in this photo: leather_like = soft textured (imitation) leather, "
                                         "often stitched or gilded; hardcover = rigid boards with a printed or cloth cover; "
                                         "paperback = flexible card cover; unclear if you cannot tell from the photo")
    cut_off: bool = Field(description="true if cut off by the image edge or hidden")
    confidence: float = Field(description="0-1 confidence in the transcription")


class ShelfReading(BaseModel):
    spines: list[Spine]
    notes: str = Field(description="one short sentence on blur, glare, occlusion or unreadable areas")


INSTRUCTIONS = """You are reading book spines in a photograph for an insurance inventory.
Return one entry for EVERY physical book you can see, ordered left to right, then top to bottom
for stacked books. Include books whose text you cannot read (legibility 'illegible', visible_text '').

Transcription rules (strict):
- Copy only characters you can actually see in this image. Do not complete, correct or guess
  titles or authors from your own knowledge of books or series, even if you recognise them.
- If part of a word is hidden or too small, write the visible part followed by '…'.
- Keep the printed capitalisation and spelling. Do not translate.
- Separate distinct printed lines with ' / '.
- binding: only what this photo shows (texture, stitching, rigid boards, a flexible cover); 'unclear' otherwise.
- Each box must cover exactly one spine (for a horizontal book, its visible spine edge).
"""


def _tiles(width: int, n: int, overlap: float = 0.08) -> list[tuple[int, int]]:
    if n <= 1:
        return [(0, width)]
    step = width / n
    pad = int(width * overlap / 2)
    return [(max(0, int(i * step) - pad), min(width, int((i + 1) * step) + pad)) for i in range(n)]


def iou(a: list[int], b: list[int]) -> float:
    """Area intersection-over-union of two [ymin, xmin, ymax, xmax] boxes."""
    iy = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ix = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    return inter / max(1, area(a) + area(b) - inter)


def same_book(a: list[int], b: list[int]) -> bool:
    """Two boxes from different tiles show the same book when the smaller lies mostly inside the
    larger horizontally AND their vertical extents agree. The vertical test stops a horizontal book
    lying across the tops of upright spines from swallowing them (bug seen 2026-11-19)."""
    ix = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    iy = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    wmin = max(1, min(a[3] - a[1], b[3] - b[1]))
    hmax = max(1, max(a[2] - a[0], b[2] - b[0]))
    return ix / wmin >= 0.6 and iy / hmax >= 0.6


def merge_tiles(tile_readings: list[tuple[tuple[int, int], ShelfReading]], width: int) -> ShelfReading:
    """Map tile-relative boxes to full-image coords and drop cross-tile duplicates (`same_book`),
    keeping the more complete copy (not cut off, then larger). Pure function: no model call."""
    found: list[tuple[Spine, float, int]] = []
    for t, ((x0, x1), part) in enumerate(tile_readings):
        tw = x1 - x0
        for s in part.spines:
            s = s.model_copy(deep=True)
            ymin, xmin, ymax, xmax = s.box_2d
            fx0, fx1 = x0 + xmin / 1000 * tw, x0 + xmax / 1000 * tw
            s.box_2d = [ymin, round(fx0 / width * 1000), ymax, round(fx1 / width * 1000)]
            centre = (fx0 + fx1) / 2
            found.append((s, min(centre - x0, x1 - centre), t))
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    kept: list[tuple[Spine, float, int]] = []
    for s, margin, t in sorted(found, key=lambda f: (f[0].cut_off, -area(f[0].box_2d), -f[1])):
        if all(kt == t or not same_book(s.box_2d, k.box_2d) for k, _, kt in kept):
            kept.append((s, margin, t))
    ordered = sorted((k for k, _, _ in kept), key=lambda s: (s.box_2d[1] + s.box_2d[3], s.box_2d[0]))
    notes = " | ".join(p.notes for _, p in tile_readings if p.notes)
    return ShelfReading(spines=ordered, notes=notes)


class CacheMiss(LookupError):
    """Raised when a replay forbids model calls and a tile has no cached answer."""


def version() -> str:
    """Prompt version + response-schema hash: changing either invalidates cached readings."""
    from .. import cache
    return f"{PROMPT_VERSION}+{cache.schema_hash(ShelfReading.model_json_schema())}"


def read_spines(image: bytes, *, tiles: int | None = None, models: list[str] | None = None,
                usage_log: Path | None = None, refresh: bool = False, allow_model: bool = True,
                cache_root: Path | None = None, max_retries: int = 3) -> tuple[ShelfReading, list[dict]]:
    """Read all spines in one image.

    Each tile's answer is cached by (model, prompt+schema version, tile bytes). Without `refresh`,
    a cached answer from any model in the chain is reused (no request). `allow_model=False` turns a
    cache miss into CacheMiss instead of a request (used by replays).
    Returns the merged reading and one provenance record per tile: model, cache hit/fresh, latency, usage.
    """
    import hashlib
    from .. import cache, config, store
    chain = models or config.VISION_MODELS
    ver = version()
    img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if tiles is None:
        tiles = max(1, round(w / h / 0.7))         # ~one tile per 0.7 image-heights of width (~10 spines per tile)
    def one(span):
        x0, x1 = span
        crop = img if (x0, x1) == (0, w) else img[:, x0:x1]
        data = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        sha = hashlib.sha256(data).hexdigest()
        hit = None if refresh else next((e for v in (ver, *EARLIER_VERSIONS) for m in chain
                                         if (e := cache.get("spines", m, v, sha, root=cache_root))), None)
        if hit:
            return ShelfReading.model_validate(hit["response"]), {"tile": [x0, x1], "tile_sha256": sha, "model": hit["model"],
                                                                  "cache": "hit", "answered_at": hit["created_at"]}
        if not allow_model:
            raise CacheMiss(f"no cached reading for tile {x0}-{x1} ({sha[:12]}) and model calls are disabled")
        result = gemini.generate([types.Part.from_bytes(data=data, mime_type="image/jpeg"), INSTRUCTIONS],
                                 schema=ShelfReading, models=chain, usage_log=usage_log,
                                 stage=f"spines:{PROMPT_VERSION}:tile{x0}-{x1}", max_retries=max_retries)
        part = result.parsed if isinstance(result.parsed, ShelfReading) else ShelfReading.model_validate_json(result.text)
        entry = cache.put("spines", result.model, ver, sha, part.model_dump(mode="json"), created_at=store.now_iso(),
                          meta={"latency_s": result.latency_s, "usage": result.usage, "tile": [x0, x1]}, root=cache_root)
        return part, {"tile": [x0, x1], "tile_sha256": sha, "model": result.model,
                      "cache": "refresh" if refresh else "fresh", "answered_at": entry["created_at"],
                      "latency_s": result.latency_s, "usage": result.usage, "attempts": [a["outcome"] for a in result.attempts]}

    spans = _tiles(w, tiles)
    # tiles are independent requests: send them together (the per-model RPM throttle still applies), so one slow
    # or failing tile does not hold up the others
    with ThreadPoolExecutor(max_workers=min(4, len(spans))) as pool:
        done = list(pool.map(one, spans))
    tile_readings = [(span, part) for span, (part, _) in zip(spans, done)]
    provenance = [prov for _, prov in done]
    return merge_tiles(tile_readings, w), provenance


def to_pixels(box_2d: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    ymin, xmin, ymax, xmax = box_2d
    return (round(xmin / 1000 * width), round(ymin / 1000 * height),
            round(xmax / 1000 * width), round(ymax / 1000 * height))
