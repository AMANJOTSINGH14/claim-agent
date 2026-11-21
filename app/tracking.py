"""Physical-book tracking across overlapping photos (Step 4.2).

1. Each read photo is aligned (ORB + RANSAC homography, weak/degenerate alignments rejected) to the most
   recent earlier photo it overlaps. Chained homographies put every photo of a connected region of the
   walk into ONE shared plane ("component"); a photo that aligns to nothing starts a new component.
2. Every spine box is mapped into its component's plane. A spine is the same physical book as an earlier
   sighting when the boxes coincide there AND the readings are compatible (a strong positional overlap is
   enough on its own). Each existing book can take at most one spine per photo, so two adjacent copies of
   one title stay two books.
3. Physical IDs (pb-0001 ...) are assigned in capture order, so re-capturing a view maps onto the same IDs.
Pairwise alignments are cached under stages/align/, so rebuilds and replays make no model calls.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import numpy as np

from .vision import align

MAX_PARENT_TRIES = 4        # earlier photos tried when aligning a new one (most recent first)
STRONG = 0.6                # box overlap (as share of the smaller box) on both axes
VERY_STRONG = 0.8
LEG_RANK = {"legible": 2, "partial": 1, "illegible": 0}


STOP = {"the", "of", "a", "an", "and", "to", "in", "on", "for", "by"}


def _words(t: str | None) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).split() if len(w) > 1 and w not in STOP]


def compatible(a: str | None, b: str | None) -> bool:
    """Two readings of the same spine: one may be partial ("the hobbit" vs "the hobbit or there and back again")."""
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return True
    short, long_ = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    hit = sum(1 for w in short if any(difflib.SequenceMatcher(None, w, x).ratio() >= 0.75 for x in long_))
    return hit / len(short) >= 0.5 or difflib.SequenceMatcher(None, " ".join(wa), " ".join(wb)).ratio() >= 0.7


def _fragment_of(short: str | None, long_: str | None) -> bool:
    """A reading cut off at the photo's edge: each of its words is part of a word of the other reading ("ROSSWAY" is
    part of "CROSSWAY"). Words under 4 letters are ignored; at least one word must remain."""
    ws = [w for w in _words(short) if len(w) >= 4]
    wl = _words(long_)
    return bool(ws) and all(any(w in x for x in wl) for w in ws)


def _inside_elsewhere(s: dict, b: dict) -> bool:
    """`s` lies inside one of book `b`'s sightings from another photo, on the shared plane (>= 80% on both axes)."""
    return any(x["frame_id"] != s["frame_id"] and min(overlap(s["box_plane"], x["box_plane"])) >= VERY_STRONG
               for x in b["sightings"] if not x.get("fragment"))


def _merge_edge_fragments(books: list[dict], placement: dict) -> None:
    """Pieces of one spine counted as another book (books-only practice runs, 2026-11-20: 9 books for 8, twice).
    Run 1: the spine cut off by the first photo's edge read "ROSSWAY / G". Run 2: the cut-off piece read "GODLY MAN /
    R. Kent Hughes / CROSSWAY", and in a later photo the reader split the same spine into two boxes, one reading only
    "R. KENT"; depending on which box took the book's place in that photo, a piece or the whole spine became a book.
    (a) A book none of whose sightings is fully legible merges into the one other book of its region that holds
        every sighting inside one of its outlines from another photo, when all its words (4+ letters) are part of
        that book's readings.
    (b) A book seen in one photo only merges into the one other book of its region that holds it inside an outline
        from another photo with a compatible reading, when that book's own sighting in this photo is not fully
        legible (a piece of the same split spine).
    Merged pieces are marked `fragment` and never name or measure the book."""
    changed = True
    while changed:
        changed = False
        for frag in list(books):
            sights = frag["sightings"]
            if all(s.get("legibility") != "legible" for s in sights):
                hosts = [b for b in books if b is not frag and b["component"] == frag["component"]
                         and all(_inside_elsewhere(s, b) for s in sights)
                         and all(_fragment_of(s.get("visible_text"), " / ".join(x.get("visible_text") or ""
                                                                                for x in b["sightings"])) for s in sights)]
                if len(hosts) == 1:
                    hosts[0]["sightings"].extend({**s, "fragment": True} for s in sights)
                    books.remove(frag)
                    changed = True
                    break
            if len(sights) == 1:
                s = sights[0]
                hosts = [b for b in books if b is not frag and b["component"] == frag["component"]
                         and _inside_elsewhere(s, b)
                         and any(compatible(s.get("visible_text"), x.get("visible_text")) for x in b["sightings"]
                                 if x["frame_id"] != s["frame_id"])
                         and any(x["frame_id"] == s["frame_id"] for x in b["sightings"])
                         and all(x.get("legibility") != "legible" for x in b["sightings"] if x["frame_id"] == s["frame_id"])]
                if len(hosts) == 1:
                    host = hosts[0]
                    host["sightings"] = [{**x, "fragment": True} if x["frame_id"] == s["frame_id"] else x
                                         for x in host["sightings"]] + [s]
                    if _rank(s) > _rank(host["best"]):
                        host["best"] = s
                    books.remove(frag)
                    changed = True
                    break


def overlap(a, b) -> tuple[float, float]:
    """Axis overlaps of two pixel boxes (x0, y0, x1, y1), each as a share of the smaller box."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / max(1e-6, min(a[2] - a[0], b[2] - b[0])), iy / max(1e-6, min(a[3] - a[1], b[3] - b[1]))


def _pair(cache_dir: Path, img_dir: Path, a_id: str, b_id: str, images: dict, exclude: dict | None = None) -> dict:
    """Cached alignment of photo b onto photo a (scale-card areas excluded, so the shelf defines the plane)."""
    exclude = exclude or {}
    masked = bool(exclude.get(a_id) or exclude.get(b_id))
    p = cache_dir / f"{b_id}__{a_id}{'__nocard' if masked else ''}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    for fid in (a_id, b_id):
        if fid not in images:
            images[fid] = align.decode((img_dir / f"{fid}.jpg").read_bytes())
    r = align.align(images[a_id], images[b_id], exclude.get(a_id), exclude.get(b_id))
    out = {"ok": r.ok, "inliers": r.inliers, "ratio": round(r.ratio, 3), "reason": r.reason,
           "H": r.H.tolist() if r.H is not None else None,
           "overlap": round(align.overlap_fraction(r.H, images[b_id].shape, images[a_id].shape), 3) if r.ok else 0.0}
    cache_dir.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out), encoding="utf-8")
    return out


def track(frames: list[dict], readings: dict[str, list[dict]], img_dir: Path, cache_dir: Path,
          exclude: dict | None = None) -> dict:
    """frames: read photos in capture order ({id, width, height}); readings: frame_id -> list of spine dicts
    (box_2d, visible_text, legibility, ...). Returns {"books": [...physical...], "frames": {...placement...}}."""
    placement, books, images = {}, [], {}
    for n, f in enumerate(frames):
        fid, w, h = f["id"], f["width"], f["height"]
        parent, H = None, np.eye(3)
        for prev in reversed(frames[max(0, n - MAX_PARENT_TRIES):n]):
            pr = _pair(cache_dir, img_dir, prev["id"], fid, images, exclude)
            if pr["ok"]:
                parent, H = prev["id"], np.array(placement[prev["id"]]["H"]) @ np.array(pr["H"])
                break
        comp = placement[parent]["component"] if parent else (max((p["component"] for p in placement.values()), default=0) + 1)
        placement[fid] = {"component": comp, "parent": parent, "H": H.tolist(), "width": w, "height": h}

        spines = readings.get(fid, [])
        mapped = []
        for i, s in enumerate(spines):
            ymin, xmin, ymax, xmax = s["box_2d"]
            px = (xmin / 1000 * w, ymin / 1000 * h, xmax / 1000 * w, ymax / 1000 * h)
            mapped.append((i, s, px, align.warp_box(H, px)))
        # candidate pairs (spine, book) in the same component, best first; one-to-one per photo
        cands = []
        for i, s, _, rb in mapped:
            for b in books:
                if b["component"] != comp:
                    continue
                best = max((overlap(rb, sg["box_plane"]) for sg in b["sightings"]), key=lambda o: min(o), default=(0, 0))
                ox, oy = best
                if ox < STRONG or oy < STRONG:
                    continue
                text_ok = compatible(s.get("visible_text"), b["best"]["visible_text"])
                if text_ok or (ox >= VERY_STRONG and oy >= VERY_STRONG):
                    cands.append((min(ox, oy) + (0.1 if text_ok else 0), i, b["id"]))
        taken_s, taken_b, assign = set(), set(), {}
        for score, i, bid in sorted(cands, reverse=True):
            if i not in taken_s and bid not in taken_b:
                taken_s.add(i); taken_b.add(bid); assign[i] = bid
        by_id = {b["id"]: b for b in books}
        for i, s, px, rb in mapped:
            sighting = {"frame_id": fid, "index": i, "box_px": [round(v, 1) for v in px],
                        "box_plane": [round(v, 1) for v in rb], "visible_text": s.get("visible_text", ""),
                        "legibility": s.get("legibility"), "text_verified": s.get("text_verified"),
                        "confidence": s.get("confidence", 0)}
            if i in assign:
                b = by_id[assign[i]]
                b["sightings"].append(sighting)
                if _rank(sighting) > _rank(b["best"]):
                    b["best"] = sighting
            else:
                books.append({"id": f"pb-{len(books) + 1:04d}", "component": comp, "sightings": [sighting], "best": sighting})
    _merge_edge_fragments(books, placement)
    # order within each component along the direction the books spread on the shared plane:
    # left-to-right for a row of upright spines, top-to-bottom for a stack of horizontal books
    for comp in {b["component"] for b in books}:
        members = [b for b in books if b["component"] == comp]
        cx = [(b["best"]["box_plane"][0] + b["best"]["box_plane"][2]) / 2 for b in members]
        cy = [(b["best"]["box_plane"][1] + b["best"]["box_plane"][3]) / 2 for b in members]
        stacked = len(members) > 1 and float(np.std(cy)) > float(np.std(cx)) and \
            all(b["best"]["box_plane"][2] - b["best"]["box_plane"][0] > b["best"]["box_plane"][3] - b["best"]["box_plane"][1] for b in members)
        if stacked:                                  # one pile of lying books: a single sequence, top to bottom
            for pos, k in enumerate(sorted(range(len(members)), key=lambda k: (cy[k], cx[k])), 1):
                members[k].update(position=pos, row=1, order="top to bottom")
            continue
        # shelf rows: upright spines whose vertical centres fall in the same band (half a median book height)
        heights = [b["best"]["box_plane"][3] - b["best"]["box_plane"][1] for b in members]
        band = 0.5 * float(np.median(heights)) if heights else 1.0
        rows: list[list[int]] = []
        for k in sorted(range(len(members)), key=lambda k: cy[k]):
            if rows and abs(cy[k] - float(np.mean([cy[j] for j in rows[-1]]))) <= band:
                rows[-1].append(k)
            else:
                rows.append([k])
        for r, row in enumerate(rows, 1):
            for pos, k in enumerate(sorted(row, key=lambda k: cx[k]), 1):
                members[k].update(position=pos, row=r, order="left to right")
    return {"books": books, "frames": placement}


def _rank(s: dict) -> tuple:
    return (s.get("text_verified") is not False, LEG_RANK.get(s.get("legibility"), 0), len(s.get("visible_text") or ""),
            s.get("confidence") or 0)
