"""Locate wall / shelving-unit corners in a photo that also shows the scale card on the same surface.

The model only POINTS at corners (pixel positions); all distances come from the card's homography on that
plane (app/vision/scale.py). If a corner is not visible the measurement is withheld, never guessed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from google.genai import types
from pydantic import BaseModel, Field

from .. import cache, config, gemini, store

PROMPT_VERSION = "corners-v1"
KIND_VERSIONS = {"wall_height": "corners-v3",    # v3: door_top named separately; ceiling above it (practice run 4)
                 "floor_width": "corners-v2"}    # v2: the side walls' floor corners, not the door trim (recording attempt 2)
LABELS = {"wall": ["floor_left", "floor_right", "ceiling_left", "ceiling_right"],
          "unit": ["top_left", "top_right", "bottom_left", "bottom_right"],
          "id_card": ["top_left", "top_right", "bottom_right", "bottom_left"],
          "paper": ["top_left", "top_right", "bottom_right", "bottom_left"],
          "wall_height": ["floor_below", "ceiling_above"],
          "floor_width": ["floor_left", "floor_right"]}
RANGES = {"wall": {"width_m": (0.8, 15.0), "height_m": (1.9, 4.5)},
          "wall_height": {"height_m": (1.9, 4.5)},
          "floor_width": {"width_m": (0.5, 15.0)},
          "unit": {"width_m": (0.25, 5.0), "height_m": (0.25, 3.0)}}


class Point(BaseModel):
    label: str
    point: list[int] = Field(description="[y, x] normalised 0-1000")


class CornerAnswer(BaseModel):
    visible: bool = Field(description="true only if the whole wall/unit and all four corners are visible")
    points: list[Point]
    notes: str


PROMPTS = {
    "wall": "This photo shows one wall of a room with a printed black-and-white card held flat on it. If the WHOLE wall "
            "is visible, point to its four corners: floor_left and floor_right (where the wall meets the floor at its left "
            "and right ends) and ceiling_left and ceiling_right (where it meets the ceiling). If any corner is hidden or "
            "outside the photo, set visible=false and give only the corners you can see. Do not guess hidden corners.",
    "unit": "This photo shows a bookcase / shelving unit with a printed black-and-white card held flat against its front. "
            "If the whole unit front is visible, point to its outer corners: top_left, top_right, bottom_left, bottom_right. "
            "If any corner is hidden or outside the photo, set visible=false and give only the visible corners. Do not guess.",
    "id_card": "Is there a plain plastic card the size of a bank card (for example an ID or university card, often shown "
               "from its back) held flat against the books in this photo? If yes and all four of its corners are visible, "
               "point to the card's corners: top_left, top_right, bottom_right, bottom_left. Ignore books, picture frames, "
               "labels and printed sheets of paper. If there is no such card, or a corner is hidden or outside the photo, "
               "set visible=false. Do not guess.",
    "wall_height": "This photo shows a wall of a room (possibly with a door) with a sheet of paper or a printed marker "
                   "stuck flat on it. Look along the vertical line through that sheet and point to: floor_below, where the "
                   "wall (or the bottom of the door) meets the floor; door_top, the top edge of the door frame or its trim, "
                   "only if a door is there; and ceiling_above, the top end of the wall, where the wall surface ends and the "
                   "ceiling begins, usually near the top of the photo and always above any door frame. If the floor or "
                   "that top end of the wall is hidden or outside the photo, set visible=false. Do not guess.",
    "floor_width": "This photo shows the end wall of a room or hallway (possibly with a door) with a sheet of paper "
                   "stuck flat on it. Point to the two inside corners at FLOOR level where this end wall meets the LEFT "
                   "side wall and the RIGHT side wall of the room: floor_left and floor_right. These are where the floor "
                   "line runs into the side walls' skirting, usually just outside the door frame. Do NOT point at the "
                   "ends of the door, its frame or its trim. If either corner is hidden (for example by furniture or a "
                   "door) or outside the photo, set visible=false and give only what you can see. Do not guess.",
    "paper": "This photo shows a wall of a room with a sheet of paper (for example a notebook page) stuck flat on it. "
             "Point to the four corners of that sheet of paper: top_left, top_right, bottom_right, bottom_left. Ignore "
             "picture frames, posters, windows, doors and switches. If there is no sheet of paper on the wall, or one of "
             "its corners is hidden or outside the photo, set visible=false. Do not guess.",
}


def locate(image: bytes, kind: str, *, usage_log: Path | None = None, allow_model: bool = True) -> dict:
    sha = hashlib.sha256(image).hexdigest()
    ver = f"{KIND_VERSIONS.get(kind, PROMPT_VERSION)}:{kind}+{cache.schema_hash(CornerAnswer.model_json_schema())}"
    hit = next((e for m in config.VISION_MODELS if (e := cache.get("corners", m, ver, sha))), None)
    if hit:
        return {**hit["response"], "model": hit["model"], "cache": "hit"}
    if not allow_model:
        raise LookupError("corner answer not cached and model calls are disabled")
    r = gemini.generate([types.Part.from_bytes(data=image, mime_type="image/jpeg"), PROMPTS[kind]], schema=CornerAnswer,
                        usage_log=usage_log, stage=f"corners:{kind}")
    ans = r.parsed if isinstance(r.parsed, CornerAnswer) else CornerAnswer.model_validate_json(r.text)
    cache.put("corners", r.model, ver, sha, ans.model_dump(mode="json"), created_at=store.now_iso(),
              meta={"latency_s": r.latency_s, "usage": r.usage})
    return {**ans.model_dump(mode="json"), "model": r.model, "cache": "fresh"}


def measure(answer: dict, card_H_px_mm, width: int, height: int, kind: str, square_factor: float = 1.0) -> dict:
    """Corner points -> width/height in metres on the card's plane, or a reason to withhold."""
    pts = {p["label"]: p["point"] for p in answer.get("points", [])}
    need = LABELS[kind]
    if not answer.get("visible") or any(k not in pts for k in need):
        return {"ok": False, "reason": f"not all {kind} corners visible ({', '.join(k for k in need if k not in pts) or 'model said hidden'})"}
    H = np.array(card_H_px_mm, dtype=np.float64)
    if kind == "floor_width":                              # the wall's floor line, end to end, on the wall's plane
        ends = []
        for label in need:
            y, x = pts[label]
            v = H @ np.array([x / 1000 * width, y / 1000 * height, 1.0])
            ends.append(v[:2] / v[2])
        w_m = float(np.linalg.norm(ends[1] - ends[0])) * square_factor / 1000
        lo, hi = RANGES[kind]["width_m"]
        if not lo <= w_m <= hi:
            return {"ok": False, "reason": f"implausible floor width {w_m:.2f} m"}
        return {"ok": True, "floor_width_m": round(w_m, 3)}
    if kind == "wall_height":                              # floor to ceiling above the reference, on its plane
        def at(label):
            y, x = pts[label]
            v = H @ np.array([x / 1000 * width, y / 1000 * height, 1.0])
            return v[:2] / v[2]
        if "door_top" in pts and pts["ceiling_above"][0] >= pts["door_top"][0] - 5:
            return {"ok": False, "reason": "the point given for the ceiling is not above the door frame"}
        h_m = float(np.linalg.norm(at("floor_below") - at("ceiling_above"))) * square_factor / 1000
        lo, hi = RANGES[kind]["height_m"]
        if not lo <= h_m <= hi:
            return {"ok": False, "reason": f"implausible wall height {h_m:.2f} m (reference not on this wall?)"}
        return {"ok": True, "height_m": round(h_m, 3)}

    def mm(label):
        y, x = pts[label]
        v = H @ np.array([x / 1000 * width, y / 1000 * height, 1.0])
        return v[:2] / v[2]
    a, b, c, d = (mm(k) for k in need)                     # wall: floor L, floor R, ceil L, ceil R; unit: TL, TR, BL, BR
    if kind == "wall":
        w = (np.linalg.norm(a - b) + np.linalg.norm(c - d)) / 2
        h = (np.linalg.norm(a - c) + np.linalg.norm(b - d)) / 2
    else:
        w = (np.linalg.norm(a - b) + np.linalg.norm(c - d)) / 2
        h = (np.linalg.norm(a - c) + np.linalg.norm(b - d)) / 2
    w_m, h_m = w * square_factor / 1000, h * square_factor / 1000
    lo_w, hi_w = RANGES[kind]["width_m"]
    lo_h, hi_h = RANGES[kind]["height_m"]
    if not (lo_w <= w_m <= hi_w and lo_h <= h_m <= hi_h):
        return {"ok": False, "reason": f"implausible {kind} size {w_m:.2f} x {h_m:.2f} m (card not on this surface?)"}
    return {"ok": True, "width_m": round(w_m, 3), "height_m": round(h_m, 3)}
