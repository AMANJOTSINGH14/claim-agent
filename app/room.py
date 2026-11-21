"""Room dimensions and areas from measured walls (Step 5.2). Pure geometry; no model, no guessing.

Inputs are walls measured on their own plane (card held flat on the wall, corners located in the photo; see
app/vision/corners.py), in the order the claimant showed them, each {width_m, height_m, photo}.
Shapes:
  * rectangle: two adjacent walls give length and width (if all four are shown, opposite walls are averaged
    and their disagreement lowers confidence);
  * rectilinear polygon: every wall plus the turn at its end ("left"/"right") -> floor polygon (shoelace);
  * anything that does not close is WITHHELD (null) with the reason.
Gross wall area = perimeter x ceiling height (openings not deducted). Shelved wall area = sum of measured
shelving-unit fronts. Areas in m2 and ft2 (1 m2 = 10.7639 ft2).
"""
from __future__ import annotations

import math
import statistics

FT2 = 10.7639
CLOSURE_TOL = 0.08          # polygon must close within 8% of its perimeter


def _r(v, n=2):
    return None if v is None else round(v, n)


def polygon(walls: list[float], turns: list[str]) -> dict:
    """Walk the walls (lengths, metres) turning 90 degrees left/right after each; closed -> area."""
    if len(walls) < 4 or len(turns) != len(walls) or any(t not in ("left", "right") for t in turns):
        return {"closed": False, "reason": "need every wall and the turn after each (left/right)"}
    x = y = 0.0
    dx, dy = 1.0, 0.0
    pts = [(0.0, 0.0)]
    for length, turn in zip(walls, turns):
        x, y = x + dx * length, y + dy * length
        pts.append((x, y))
        dx, dy = (-dy, dx) if turn == "left" else (dy, -dx)
    gap = math.hypot(x, y)
    perim = sum(walls)
    if gap > CLOSURE_TOL * perim:
        return {"closed": False, "reason": f"walls do not close (gap {gap:.2f} m of {perim:.2f} m perimeter)"}
    area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts[:-1], pts[1:]))) / 2
    return {"closed": True, "area_m2": area, "perimeter_m": perim, "closure_gap_m": gap, "points": pts[:-1]}


def assemble(walls: list[dict], units: list[dict], turns: list[str] | None = None,
             heights_only: list[dict] | None = None) -> dict:
    """walls/units: [{"width_m", "height_m", "photo"}] measured on their own planes; heights_only: [{"height_m",
    "photo"}] from wall photos whose ends were not in view (floor and ceiling above and below the reference only).
    Returns the packet's room block."""
    out = {"length_m": None, "width_m": None, "height_m": None, "floor_area_m2": None, "floor_area_ft2": None,
           "wall_area_m2": None, "wall_area_ft2": None, "shelved_wall_area_m2": None, "shelved_wall_area_ft2": None,
           "shape": None, "scale_method": "scale card held flat on each wall/unit; corners located in the photo; "
                                         "planar homography (no depth sensor)",
           "confidence": None, "supporting_photos": sorted({w["photo"] for w in walls} | {u["photo"] for u in units}
                                                          | {h["photo"] for h in heights_only or []}),
           "walls_measured": len(walls), "withheld": []}
    heights = [w["height_m"] for w in walls if w.get("height_m")] + [h["height_m"] for h in heights_only or []]
    if walls:                                       # each wall shown whole: its own area, whatever the floor shape
        out["walls_shown"] = [{"photo": w["photo"], "width_m": _r(w["width_m"]), "height_m": _r(w["height_m"]),
                               "area_m2": _r(w["width_m"] * w["height_m"])} for w in walls]
        shown = sum(w["width_m"] * w["height_m"] for w in walls)
        out["walls_shown_area_m2"], out["walls_shown_area_ft2"] = _r(shown), _r(shown * FT2, 1)
    if heights:
        out["height_m"] = _r(statistics.median(heights))
    if units:
        sh = sum(u["width_m"] * u["height_m"] for u in units)
        out["shelved_wall_area_m2"], out["shelved_wall_area_ft2"] = _r(sh), _r(sh * FT2, 1)
    else:
        out["withheld"].append("shelved wall area: no shelving unit measured")
    widths = [w["width_m"] for w in walls]
    perimeter = None
    conf = []
    if turns:                                       # every wall + turn known: general rectilinear room
        poly = polygon(widths, turns)
        if poly["closed"]:
            out.update(shape=f"rectilinear, {len(walls)} walls", floor_area_m2=_r(poly["area_m2"]))
            perimeter = poly["perimeter_m"]
            xs, ys = [p[0] for p in poly["points"]], [p[1] for p in poly["points"]]
            out["length_m"], out["width_m"] = _r(max(xs) - min(xs)), _r(max(ys) - min(ys))
            conf.append(1 - poly["closure_gap_m"] / perimeter)
        else:
            out["withheld"].append(f"floor area: {poly['reason']}")
    elif len(walls) >= 2:
        if len(walls) >= 4:
            a, b = (widths[0] + widths[2]) / 2, (widths[1] + widths[3]) / 2
            disagreement = max(abs(widths[0] - widths[2]) / a, abs(widths[1] - widths[3]) / b)
            conf.append(max(0.0, 1 - disagreement * 3))
            if disagreement > 0.15:
                out["withheld"].append(f"floor area: opposite walls differ by {disagreement:.0%}; the room may not be rectangular")
                a = b = None
        else:
            a, b = widths[0], widths[1]
            conf.append(0.7)                       # rectangle assumed, opposite walls not seen
        if a and b:
            out.update(shape="rectangle (assumed)" if len(walls) < 4 else "rectangle (4 walls)",
                       length_m=_r(max(a, b)), width_m=_r(min(a, b)), floor_area_m2=_r(a * b))
            perimeter = 2 * (a + b)
    else:
        out["withheld"].append("floor area: fewer than two walls measured")
    if out["floor_area_m2"] is not None:
        out["floor_area_ft2"] = _r(out["floor_area_m2"] * FT2, 1)
    if perimeter and out["height_m"]:
        out["wall_area_m2"] = _r(perimeter * out["height_m"])
        out["wall_area_ft2"] = _r(perimeter * out["height_m"] * FT2, 1)
        out["wall_area_note"] = "gross: perimeter x ceiling height; doors/windows not deducted"
    else:
        out["withheld"].append("wall area: needs the room perimeter and the ceiling height")
    if len(heights) > 1:
        spread = (max(heights) - min(heights)) / statistics.median(heights)
        conf.append(max(0.0, 1 - spread * 3))
    out["confidence"] = _r(min(conf), 2) if conf else None
    return out
