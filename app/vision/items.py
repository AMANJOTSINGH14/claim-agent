"""Detect non-book items in one photo (Step 6.2). Brand/model only if visibly printed; no guessing."""
from __future__ import annotations

import hashlib
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
from google.genai import types
from pydantic import BaseModel, Field

from .. import cache, config, gemini, store

PROMPT_VERSION = "items-v3"
MAX_SIDE = 1600


class Category(str, Enum):
    shelving = "shelving"
    furniture = "furniture"
    appliance = "appliance"
    lamp = "lamp"
    portrait = "portrait"
    framed_art = "framed_art"
    rug = "rug"
    electronics = "electronics"
    decor = "decor"
    other = "other"                    # anything else in the room that is not a book (the brief: "everything")


class Item(BaseModel):
    box_2d: list[int] = Field(description="[ymin, xmin, ymax, xmax] 0-1000")
    category: Category
    description: str = Field(description="short plain description, e.g. 'white 5-shelf bookcase', 'black floor lamp'")
    material: str | None = Field(description="material only if clearly visible (wood, metal, fabric, glass...), else null")
    brand_model: str | None = Field(description="brand or model ONLY if its text/logo is visibly printed in the photo, else null")
    confidence: float


class ItemsAnswer(BaseModel):
    items: list[Item]


INSTRUCTIONS = """List every separate object visible in this photo that is NOT a book: the room's contents, large or
small, as a claimant would list them for an insurer. Categories: shelving (bookcases, shelf units), furniture (chairs,
sofas, tables, desks, beds, cabinets), appliance (fans, heaters, kettles, coffee machines), lamp, portrait (painted or
photographic portrait of a person), framed_art (any other framed picture, print or painting), rug, electronics
(computers, screens, phones, headphones, speakers, chargers), decor (objects kept for display: vases, clocks, plants,
ornaments), other (everyday things and anything else: cups, bottles, jugs, toiletries, food, bags, umbrellas, wallets,
boxes). A product in its box takes the product's category (headphones in their box: electronics). One entry per
physical object, with a tight box. Do not list parts of the building: doors, windows, walls, floor, ceiling, ceiling
lights and other fixed light fittings, smoke detectors, radiators, light switches, sockets, built-in fittings. Do not
list the measuring aids: a card held flat against the books, or a sheet of paper stuck on a wall.
Give brand_model only if a brand name or model is actually readable in the photo; never infer it from the shape.
Skip people, documents and anything you cannot see clearly."""


def detect(image: bytes, *, usage_log: Path | None = None, allow_model: bool = True, refresh: bool = False,
           max_retries: int = 3) -> dict:
    img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    s = MAX_SIDE / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
    sha = hashlib.sha256(data).hexdigest()
    ver = f"{PROMPT_VERSION}+{cache.schema_hash(ItemsAnswer.model_json_schema())}"
    hit = None if refresh else next((e for m in config.VISION_MODELS if (e := cache.get("items", m, ver, sha))), None)
    if hit:
        return {"items": hit["response"]["items"], "provenance": {"model": hit["model"], "cache": "hit"}}
    if not allow_model:
        raise LookupError("items not cached and model calls are disabled")
    r = gemini.generate([types.Part.from_bytes(data=data, mime_type="image/jpeg"), INSTRUCTIONS], schema=ItemsAnswer,
                        usage_log=usage_log, stage=f"items:{PROMPT_VERSION}", spill=True,
                        max_retries=max_retries)
    ans = r.parsed if isinstance(r.parsed, ItemsAnswer) else ItemsAnswer.model_validate_json(r.text)
    out = ans.model_dump(mode="json")
    cache.put("items", r.model, ver, sha, out, created_at=store.now_iso(), meta={"latency_s": r.latency_s, "usage": r.usage})
    return {"items": out["items"], "provenance": {"model": r.model, "cache": "refresh" if refresh else "fresh",
                                                 "latency_s": r.latency_s, "usage": r.usage}}
