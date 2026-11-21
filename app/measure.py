"""Measurements in centimetres from the scale card, region by region (Step 5.1).

For each region (component) from tracking:
  1. find photos where the card is detected (cached per photo in stages/scale/);
  2. reference card = most corners; plane->mm = card(px->mm) . inverse(photo->plane);
  3. parallax check: every other card sighting in the region must agree with the shelf-plane alignment
     (mean corner error <= 3% of the card's size) -- otherwise the card is not on the shelf plane: withhold;
  4. measure each book's best sighting in its own photo (photo->mm = plane->mm . photo->plane), with
     optional refinement of the side edges for upright spines and top/bottom edges for horizontal spines;
  5. plausibility: median upright height must be 10-45 cm, else withhold the region.
Shelf run (cm) of a region = sum of upright thicknesses + one footprint per horizontal stack (the longest
book lying in it). Scale = measured card square (if entered) else nominal 30 mm, flagged.
The reference may instead be a plain card of bank-card size (85.60 x 53.98 mm, ISO/IEC 7810 ID-1): located by
the model, snapped to its edges (stages/card/, see pipeline.card_stage); its long side can be measured by the
claimant. A printed card in the same region is preferred (more, and exact, corner points).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import store
from .vision import align, scale

PARALLAX_MAX = 0.03
HEIGHT_RANGE_CM = (10.0, 45.0)


def card_in_photo(cache_dir: Path, img_dir: Path, frame_id: str, fallback_roots=()) -> dict | None:
    """The scale reference in one photo: the printed card or wall marker (detected here, cached in cache_dir),
    else a bank-card-size card located earlier by pipeline.card_stage (<stages>/card/<frame>.json)."""
    p = cache_dir / f"{frame_id}.json"
    cached = store.read_json(p)
    if cached is not None:
        d = cached or None
    else:
        d = scale.detect(align.decode((img_dir / f"{frame_id}.jpg").read_bytes()))
        store.write_json(p, d or {})
    if d and d.get("H"):
        return d
    for root in (cache_dir.parent, *[r for r in fallback_roots if r]):
        if (c := store.read_json(root / "card" / f"{frame_id}.json") or {}).get("H"):
            return c
    return None


def _covered_share(box, card: dict | None) -> float:
    """Share of a spine box (x0, y0, x1, y1) that the card's outline covers in the same photo."""
    if not card or not card.get("corners_px"):
        return 0.0
    pts = np.float32(card["corners_px"])
    cx0, cy0 = pts.min(axis=0)
    cx1, cy1 = pts.max(axis=0)
    ix = max(0.0, min(box[2], cx1) - max(box[0], cx0))
    iy = max(0.0, min(box[3], cy1) - max(box[1], cy0))
    return ix * iy / max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))


def _card_hides_end(box, card):
    if not card or not card.get("corners_px"):
        return False
    x0, y0, x1, y1 = box
    polygon = cv2.convexHull(np.float32(card["corners_px"]))
    if x1 - x0 > y1 - y0:
        ends = [[(x, y0 + t * (y1 - y0)) for t in (.3, .5, .7)] for x in (x0, x1)]
    else:
        ends = [[(x0 + t * (x1 - x0), y) for t in (.3, .5, .7)] for y in (y0, y1)]
    tolerance = .025 * max(x1 - x0, y1 - y0)
    # Any of the three points: books-only practice run (2026-11-20), the card covered part of one spine's top and
    # the box ended at the card's edge; requiring all three let it be measured 28% short.
    return any(any(cv2.pointPolygonTest(polygon, (float(x), float(y)), True) >= -tolerance
                   for x, y in end) for end in ends)


def _card_patch(gray, quad):
    target = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
    H = cv2.getPerspectiveTransform(np.float32(quad), target)
    return cv2.warpPerspective(gray, H, (64, 64))[4:-4, 4:-4]


def card_patch_matches(reference, current):
    return min(reference.std(), current.std()) > 10 and cv2.matchTemplate(
        current, reference, cv2.TM_CCOEFF_NORMED)[0, 0] >= .8


def card_view_changed(previous, current, H, card):
    """Compare the card-sized part of two overlapping photos even when it occupies very few pixels."""
    if not card or not card.get("H") or not card.get("corners_px"):
        return False
    quad = np.float32(card["corners_px"])
    projected = align.warp_points(np.linalg.inv(H), quad)
    h, w = current.shape[:2]
    if not np.all((projected >= 0) & (projected < [w, h])):
        return False
    before = _card_patch(cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY), quad)
    after = _card_patch(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), projected)
    return before.std() > 10 and not card_patch_matches(before, after)


def _repeat_thickness(book, pose, occluders, plane_mm, to_plane, img_dir, images, factor):
    observations = {}
    for s in book.get("sightings", []):
        fid = s["frame_id"]
        if fid in observations or fid not in to_plane or s.get("fragment") or not s.get("box_px"):
            continue
        x0, y0, x1, y1 = s["box_px"]
        if fid not in images:
            images[fid] = cv2.imread(str(img_dir / f"{fid}.jpg"), cv2.IMREAD_GRAYSCALE)
        gray = images[fid]
        if gray is None:
            continue
        box = [x0, y0, x1, y1]
        if pose == "horizontal":
            band = [x0 + .15 * (x1-x0), y0, x1 - .15 * (x1-x0), y1]
        else:
            band = [x0, y0 + .15 * (y1-y0), x1, y1 - .15 * (y1-y0)]
        if _covered_share(band, occluders.get(fid)) > .05:
            continue
        edges = (scale.spine_profile_edges(gray, box) if pose == "horizontal" else
                 scale.spine_profile_edges(gray.T, [y0, x0, y1, x1]))
        if edges is None:
            continue
        if pose == "horizontal":
            box[1], box[3] = edges
        else:
            box[0], box[2] = edges
        m = scale.measure_box(plane_mm @ to_plane[fid], box, pose)
        observations[fid] = m["spine_thickness_cm"] * factor
    if len(observations) < 2:
        return None
    clusters = [{k for k, v in observations.items() if v >= low and v <= low * 1.12}
                for low in observations.values() if low > 0]
    if clusters:
        support = max(clusters, key=len)
        if len(support) >= 2 and len(support) >= len(observations) / 2 and not any(
                len(c) == len(support) and c.isdisjoint(support) for c in clusters):
            return round(float(np.median([observations[k] for k in support])), 1), sorted(support)
    return None


def _boundary(gray, x0: float, x1: float, ya: float, yb: float) -> float:
    """Where two books touch inside an overlap of their boxes: the strongest horizontal edge between rows ya and yb
    (across the columns both books share); the middle if there is no clear edge."""
    if gray is None or yb - ya < 4:
        return (ya + yb) / 2
    h, w = gray.shape[:2]
    r0, r1, c0, c1 = max(0, int(ya)), min(h, int(np.ceil(yb))), max(0, int(x0)), min(w, int(np.ceil(x1)))
    if r1 - r0 < 4 or c1 - c0 < 8:
        return (ya + yb) / 2
    band = cv2.GaussianBlur(gray[max(0, r0 - 2):min(h, r1 + 2), c0:c1], (3, 3), 0).astype(np.float32)
    rows = np.abs(cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)[2:2 + (r1 - r0)]
    if rows.size == 0 or rows.max() < 2 * np.median(rows) + 1e-6:
        return (ya + yb) / 2
    return float(r0 + int(np.argmax(rows)))


def _clamp_in_stack(box, book: dict, frame_id: str, books: list[dict], poses: dict, gray=None) -> list:
    """Books lying in a pile cannot overlap. Where a spine's box overlaps the box of the book directly above or below
    it in the same photo (the model's boxes for a tight pile often do), the boundary is the edge where the two books
    touch inside the overlap (_boundary), or the middle of the overlap when no edge is clear."""
    x0, y0, x1, y1 = box
    cy = (y0 + y1) / 2
    above = below = None
    for other in books:
        if other is book or poses.get(other["id"], "upright") != "horizontal":
            continue
        for sg in other.get("sightings") or []:
            if sg["frame_id"] != frame_id or not sg.get("box_px"):
                continue
            ox0, oy0, ox1, oy1 = sg["box_px"]
            if min(x1, ox1) - max(x0, ox0) < 0.5 * min(x1 - x0, ox1 - ox0):
                continue                                   # not in the same pile
            ocy = (oy0 + oy1) / 2
            if ocy < cy and (above is None or ocy > (above[1] + above[3]) / 2):
                above = sg["box_px"]
            if ocy > cy and (below is None or ocy < (below[1] + below[3]) / 2):
                below = sg["box_px"]
    hgt = max(1e-6, y1 - y0)                          # a neighbour box covering over half of this one is the wrong one
    if above and above[3] > y0 and (above[3] - y0) / hgt < 0.5:
        y0 = _boundary(gray, max(x0, above[0]), min(x1, above[2]), y0, above[3])
    if below and below[1] < y1 and (y1 - below[1]) / hgt < 0.5:
        y1 = _boundary(gray, max(x0, below[0]), min(x1, below[2]), below[1], y1)
    return [x0, y0, x1, y1] if y1 - y0 > 2 else list(box)


def _measuring_sighting(book: dict, cards: dict, frames_ok: set, shapes=None) -> dict:
    """The sighting to measure a book from: its best reading, unless the scale card covers part of that spine
    (practice run 4: two lying books came out 22% and 31% short where the card hid their ends). Then the
    least-covered sighting of the same book on the same plane, the longest one on ties."""
    best = book["best"]
    if shapes:
        def rank(s):
            fid = s["frame_id"]
            x0, y0, x1, y1 = s["box_px"]
            h, w = shapes[fid]
            cover = _covered_share(s["box_px"], cards.get(fid))
            clipped = min(x0 / w, y0 / h, 1 - x1 / w, 1 - y1 / h) < 0.008
            return (_card_hides_end(s["box_px"], cards.get(fid)), cover >= .05, clipped, round(cover, 2), fid not in cards,
                    -max(x1 - x0, y1 - y0))
        options = [s for s in book.get("sightings", []) if s["frame_id"] in shapes and s.get("box_px")
                   and not s.get("fragment")]
        if options:
            return min(options, key=rank)
    if _covered_share(best["box_px"], cards.get(best["frame_id"])) < 0.05:
        return best
    options = [x for x in book.get("sightings") or [best] if x.get("box_px") and x["frame_id"] in frames_ok
               and not x.get("fragment")]
    return min(options or [best], key=lambda x: (round(_covered_share(x["box_px"], cards.get(x["frame_id"])), 2),
                                                 -max(x["box_px"][2] - x["box_px"][0], x["box_px"][3] - x["box_px"][1])))


def size_factor(card: dict, square_mm: float | None, card_long_mm: float | None) -> float:
    """Claimant's ruler correction for the reference in use (1.0 when not measured)."""
    if card.get("kind") == "id_card":
        return (card_long_mm or scale.ID_CARD_MM[0]) / scale.ID_CARD_MM[0]
    if card.get("kind") == "paper":
        return 1.0                                      # the page's measured size is already in its homography
    return (square_mm or scale.NOMINAL_SQUARE_MM) / scale.NOMINAL_SQUARE_MM


def scale_basis_text(card: dict, square_mm: float | None, card_long_mm: float | None) -> str:
    if card.get("kind") == "id_card":
        return (f"bank-card-size card, long side measured by the claimant: {card_long_mm} mm" if card_long_mm else
                "bank-card-size card assumed to be the standard 85.60 x 53.98 mm (ISO/IEC 7810 ID-1; not measured)")
    return (f"card square measured by the claimant: {square_mm} mm" if square_mm else
            f"nominal card square {scale.NOMINAL_SQUARE_MM:.0f} mm (printed size not measured yet)")


def card_outline(d: dict) -> list:
    """Polygon around the whole printed card (inner corners hull grown by ~1 square on every side)."""
    pts = np.float32(d["corners_px"])
    hull = cv2.convexHull(pts).reshape(-1, 2)
    c = hull.mean(axis=0)
    grow = 1.25 if d.get("kind") == "id_card" else 1.6          # outer corners (+ the fingertip) vs inner corners
    return ((hull - c) * grow + c).tolist()


def card_exclusions(frame_ids, img_dir: Path, cache_dir: Path, fallback_roots=()) -> dict:
    return {f: [card_outline(d)] for f in frame_ids if (d := card_in_photo(cache_dir, img_dir, f, fallback_roots))}


def _card_px_size(d: dict) -> float:
    pts = np.float32(d["corners_px"])
    return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))


def measure_regions(tr: dict, poses: dict, img_dir: Path, cache_dir: Path, square_mm: float | None,
                    refine: bool = True, card_long_mm: float | None = None, fallback_roots=()) -> dict:
    """tr = tracking.track(...) output; poses: book id -> pose. Returns {"books": {id: {...}}, "regions": {comp: {...}}}."""
    placement = tr["frames"]
    out_books, regions = {}, {}
    images: dict[str, np.ndarray] = {}
    for comp in sorted({p["component"] for p in placement.values()}):
        photos = [fid for fid, p in placement.items() if p["component"] == comp]
        cards = {fid: d for fid in photos if (d := card_in_photo(cache_dir, img_dir, fid, fallback_roots))}
        reg = {"photos": photos, "card_photos": sorted(cards), "valid": False}
        regions[comp] = reg
        if not cards:
            reg["reason"] = "no scale card seen in this region"
            continue
        def reference_quality(fid):
            card = cards[fid]
            points = np.asarray(card.get("corners_px", []))
            if not len(points):
                return card["corners"], -1., 0.
            skew = 0.
            if len(points) == 4:
                sides = np.roll(points, -1, axis=0) - points
                lengths = np.linalg.norm(sides, axis=1)
                directions = sides / np.maximum(lengths[:, None], 1e-8)
                skew = np.max(abs(np.sum(directions * np.roll(directions, 1, axis=0), axis=1)))
                skew += np.max(abs(lengths / np.maximum(np.roll(lengths, 2), 1e-8) - 1))
            return card["corners"], -skew, _card_px_size(card)
        ref = max(cards, key=reference_quality)
        factor = size_factor(cards[ref], square_mm, card_long_mm)
        reg["scale_basis"] = scale_basis = scale_basis_text(cards[ref], square_mm, card_long_mm)
        reg["reference_kind"] = cards[ref].get("kind")
        Hpx_mm = np.array(cards[ref]["H"])
        to_plane = {f: np.array(placement[f]["H"]) for f in photos}
        plane_mm = Hpx_mm @ np.linalg.inv(to_plane[ref])
        errs = []
        for f, d in cards.items():                      # parallax: does the card move with the shelf plane?
            if f == ref:
                continue
            common = sorted(set(d["ids"]) & set(cards[ref]["ids"]))
            if len(common) < 4:
                continue
            ref_px = np.float32([cards[ref]["corners_px"][cards[ref]["ids"].index(i)] for i in common])
            f_px = np.float32([d["corners_px"][d["ids"].index(i)] for i in common])
            pred = align.warp_points(np.linalg.inv(to_plane[f]) @ to_plane[ref], ref_px)
            errs.append(float(np.mean(np.linalg.norm(pred - f_px, axis=1))) / _card_px_size(d))
        reg["parallax_error"] = round(max(errs), 4) if errs else None
        if errs and max(errs) > PARALLAX_MAX:
            reg["reason"] = (f"card does not move with the shelf plane between photos (error {max(errs):.1%}); "
                             "it was probably not held flat against the spines")
            continue
        occluders = dict(cards)
        if refine and cards[ref].get("kind") == "id_card":
            ref_points = np.float32(cards[ref]["corners_px"])
            sighted = {s["frame_id"] for b in tr["books"] if b["component"] == comp
                       for s in b.get("sightings") or [b["best"]]}
            for fid in [ref, *sorted(sighted - cards.keys())]:
                if fid not in images:
                    images[fid] = cv2.imread(str(img_dir / f"{fid}.jpg"), cv2.IMREAD_GRAYSCALE)
                if fid == ref:
                    template = _card_patch(images[ref], ref_points)
                    continue
                quad = align.warp_points(np.linalg.inv(to_plane[fid]) @ to_plane[ref], ref_points)
                patch = _card_patch(images[fid], quad)
                # An aligned shelf alone does not prove the operator left the card in place.
                if card_patch_matches(template, patch):
                    occluders[fid] = {"corners_px": quad.tolist()}
        shapes = {fid: (placement[fid]["height"], placement[fid]["width"]) for fid in photos
                  if placement[fid].get("height") and placement[fid].get("width")}
        meas = {}
        reg["withheld_books"] = {}
        for b in tr["books"]:
            if b["component"] != comp:
                continue
            s = _measuring_sighting(b, occluders, set(to_plane), shapes)
            box = list(s["box_px"])
            if _card_hides_end(box, occluders.get(s["frame_id"])):
                reg["withheld_books"][b["id"]] = "the reference card obscures a spine end in the available measurement view"
                continue
            pose = poses.get(b["id"], "upright")
            edge_refined = False
            if refine:
                if s["frame_id"] not in images:
                    image = align.decode((img_dir / f"{s['frame_id']}.jpg").read_bytes())
                    images[s["frame_id"]] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                gray = images[s["frame_id"]]
                if pose == "horizontal":
                    edges = scale.horizontal_spine_edges(gray, box)
                    if edges is not None:
                        box[1], box[3] = edges
                        edge_refined = True
                else:
                    box[0], box[2] = scale.refine_x(gray, box)
                    edge_refined = True
            if pose == "horizontal":
                box = _clamp_in_stack(box, b, s["frame_id"], tr["books"], poses, images.get(s["frame_id"]))
            m = scale.measure_box(plane_mm @ to_plane[s["frame_id"]], box, pose)
            meas[b["id"]] = {k: round(v * factor, 1) for k, v in m.items()}
            meas[b["id"]]["edge_refined"] = edge_refined
            meas[b["id"]]["frame_id"] = s["frame_id"]
            repeated = _repeat_thickness(b, pose, occluders, plane_mm, to_plane, img_dir, images, factor) if refine else None
            if repeated:
                meas[b["id"]]["spine_thickness_cm"], meas[b["id"]]["thickness_frames"] = repeated
                meas[b["id"]]["edge_refined"] = True
        uprights = [meas[b["id"]]["spine_height_cm"] for b in tr["books"] if b["id"] in meas and poses.get(b["id"]) != "horizontal"]
        heights = uprights or [m["spine_height_cm"] for m in meas.values()]
        med = float(np.median(heights)) if heights else None
        reg["median_height_cm"] = med
        if med is None or not (HEIGHT_RANGE_CM[0] <= med <= HEIGHT_RANGE_CM[1]):
            reg["reason"] = f"implausible scale: median book height {med} cm (card on a different plane?)"
            continue
        reg["valid"] = True
        reg["plane_mm"] = (np.diag([factor, factor, 1.0]) @ plane_mm).tolist()      # mm on the plane, card size applied
        reg["reference_photo"] = ref
        reg["card_reproj_mm"] = cards[ref]["reproj_mm"]
        # shelf run: uprights by thickness, horizontal stacks once by their longest lying book
        run, stacks = 0.0, []
        for b in tr["books"]:
            if b["id"] not in meas:
                continue
            if poses.get(b["id"]) != "horizontal":
                run += meas[b["id"]]["spine_thickness_cm"]
                continue
            x0, _, x1, _ = b["best"]["box_plane"]
            for st in stacks:
                if min(x1, st["x1"]) - max(x0, st["x0"]) > 0.5 * min(x1 - x0, st["x1"] - st["x0"]):
                    st["x0"], st["x1"] = min(x0, st["x0"]), max(x1, st["x1"])
                    st["len"] = max(st["len"], meas[b["id"]]["spine_height_cm"])
                    break
            else:
                stacks.append({"x0": x0, "x1": x1, "len": meas[b["id"]]["spine_height_cm"]})
        reg["shelf_run_cm"] = round(run + sum(st["len"] for st in stacks), 1)
        reg["stacks"] = len(stacks)
        for bid, m in meas.items():
            what = "bank-card-size card" if cards[ref].get("kind") == "id_card" else "scale card"
            out_books[bid] = {**m, "basis": f"{what} in {ref} on the shelf plane of {reg_name(comp)}",
                              "scale_basis": scale_basis}
    return {"books": out_books, "regions": regions}


def reg_name(comp: int) -> str:
    return f"region-{comp}"
