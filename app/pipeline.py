"""Sweep processing as explicit, replayable stages.

  read       frame bytes            -> stages/read/<frame>.json       (model or cache or fixture)
  catalogue  read stage output      -> stages/catalogue/<frame>.json  (Open Library or cache or fixture)
  books      all stage outputs + corrections -> books[]               (pure: no I/O beyond reading stage files)
  packet     state + books          -> claim_packet.json, report.html (pure)

Each stage record carries provenance: what answered (model / catalogue), whether it was a cache hit
or a fresh request, when the answer was produced, and how long the stage took.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

from . import catalogue, config, measure, room, statements, store, tracking
from .vision import align, corners, items as items_vision, scale as scale_vision, spines, verify

FIXTURE_READINGS = config.ROOT / "tests" / "fixtures" / "readings"
FIXTURE_VERIFY = config.ROOT / "tests" / "fixtures" / "verify"
CATALOGUE_LIMIT_PER_FRAME = 60         # catalogue lookups per photo (cached; Open Library is free)


def _write(path: Path, record: dict) -> dict:
    store.write_json(path, record, indent=1)
    return record


WALL_VIEW_NOTE = ("wall view (the wall marker is in the photo): used for room geometry and items; spines are not read "
                  "here, so distant, unreadable spines are not counted as extra books")


def read_stage(stage_root: Path, frame_path: Path, frame_id: str, mode: str, *, refresh: bool = False,
               allow_model: bool = True, usage_log: Path | None = None, wall_view: bool = False,
               max_retries: int = 3) -> dict:
    data = frame_path.read_bytes()
    t0 = time.monotonic()
    if wall_view:
        reading = spines.ShelfReading(spines=[], notes=WALL_VIEW_NOTE)
        prov = [{"model": None, "cache": "skipped", "reason": "wall view"}]
    elif mode == "fixture":
        sha = hashlib.sha256(data).hexdigest()[:16]
        path = FIXTURE_READINGS / f"{sha}.json"
        if not path.exists():
            raise LookupError("fixture mode: no recorded reading for this image")
        rec = json.loads(path.read_text(encoding="utf-8"))
        reading = spines.ShelfReading.model_validate(rec["reading"])
        prov = [{"model": rec["provenance"]["model"], "cache": "fixture", "answered_at": rec["provenance"].get("recorded")}]
    else:
        reading, prov = spines.read_spines(data, refresh=refresh, allow_model=allow_model, usage_log=usage_log,
                                           max_retries=max_retries)
    return _write(stage_root / "read" / f"{frame_id}.json", {
        "stage": "read", "frame_id": frame_id, "frame_sha256": hashlib.sha256(data).hexdigest(),
        "version": spines.version(), "mode": mode, "completed_at": store.now_iso(),
        "duration_s": round(time.monotonic() - t0, 3), "provenance": prov,
        "reading": reading.model_dump(mode="json")})


def verify_stage(stage_root: Path, frame_path: Path, read_record: dict, mode: str, *, refresh: bool = False,
                 allow_model: bool = True, usage_log: Path | None = None, max_retries: int = 3) -> dict:
    """Second, independent reading of each spine crop (see app/vision/verify.py)."""
    t0 = time.monotonic()
    data = frame_path.read_bytes()
    reading = spines.ShelfReading.model_validate(read_record["reading"])
    crops_dir = stage_root / "crops" / read_record["frame_id"]
    if mode == "fixture":
        rec_path = FIXTURE_VERIFY / f"{hashlib.sha256(data).hexdigest()[:16]}.json"
        out = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else \
            {"results": {}, "provenance": [{"note": "no recorded verification"}]}
        out["provenance"] = [{"model": p.get("model"), "cache": "fixture", "recorded_as": p.get("cache")}
                             for p in out["provenance"]]
        import cv2, numpy as np
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        crops_dir.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(reading.spines):
            cv2.imwrite(str(crops_dir / f"{i:03d}.jpg"), verify.crop(img, s.box_2d), [cv2.IMWRITE_JPEG_QUALITY, 85])
    else:
        # every model that read a tile of this photo is excluded, so the check stays independent after a fallback
        readers = sorted({p.get("model") for p in read_record["provenance"] if p.get("model")})
        out = verify.verify_frame(data, reading, reader_model=readers, usage_log=usage_log, refresh=refresh,
                                  allow_model=allow_model, crops_dir=crops_dir, max_retries=max_retries)
    return _write(stage_root / "verify" / f"{read_record['frame_id']}.json", {
        "stage": "verify", "frame_id": read_record["frame_id"], "version": verify.version(), "mode": mode,
        "completed_at": store.now_iso(), "duration_s": round(time.monotonic() - t0, 3), **out})


def catalogue_stage(stage_root: Path, read_record: dict, *, offline: bool, refresh: bool = False,
                    verify_record: dict | None = None) -> dict:
    """Catalogue lookups only for legible spines whose title the independent verifier supports
    (when no verification exists, e.g. an old sweep, legible spines are looked up and flagged)."""
    t0 = time.monotonic()
    reading = spines.ShelfReading.model_validate(read_record["reading"])
    checks = (verify_record or {}).get("results", {})
    matches = {}
    tried = 0
    for idx, s in enumerate(reading.spines):
        if s.legibility.value != "legible" or tried >= CATALOGUE_LIMIT_PER_FRAME:
            continue
        check = checks.get(str(idx), {})
        if checks and not check.get("verified"):
            # A crop sometimes reads just the main title, whereas the wide photo
            # also transcribes the subtitle. Require an exact, independent line
            # and a unique catalogue work with the same full author name.
            crop_title = catalogue.norm(check.get("verifier_text"))
            lines = [catalogue.norm(line) for line in (s.title_text or "").split(" / ")]
            author = catalogue.norm(s.author_text)
            if len(lines) > 1 and len(crop_title) >= 3 and crop_title in lines and len(author.split()) >= 2:
                tried += 1
                found = catalogue.search(crop_title, s.author_text, offline=offline, refresh=refresh)
                exact = {doc["key"]: doc for doc in found["docs"] if doc.get("key")
                         and catalogue.norm(doc.get("title")) == crop_title
                         and author in [catalogue.norm(name) for name in doc.get("author_name") or []]
                         and doc.get("edition_count") != 0}
                if len(exact) == 1:
                    doc = next(iter(exact.values()))
                    matches[str(idx)] = {"matched": True, "title": doc["title"], "authors": doc["author_name"],
                        "work_key": doc["key"], "first_publish_year": doc.get("first_publish_year"), "score": 1.0,
                        "catalogue": "openlibrary", "lookup_source": found["source"], "lookup_url": found.get("url"),
                        "retrieved_at": found.get("retrieved_at"), "query": crop_title,
                        "basis": "exact crop title line and full author on the wide view"}
            continue
        tried += 1
        matches[str(idx)] = catalogue.match(s.title_text, s.author_text, offline=offline, refresh=refresh,
                                            publisher_text=s.publisher_text)
    return _write(stage_root / "catalogue" / f"{read_record['frame_id']}.json", {
        "stage": "catalogue", "frame_id": read_record["frame_id"], "completed_at": store.now_iso(),
        "duration_s": round(time.monotonic() - t0, 3), "limit_per_frame": CATALOGUE_LIMIT_PER_FRAME,
        "matches": matches})


ISBN_RE = re.compile(r"\b(97[89][- ]?(?:\d[- ]?){9}\d|\d{9}[\dXx])\b")


def _isbn_on_spine(text: str | None) -> str | None:
    """An ISBN printed on the spine is evidence of the edition; nothing else is (spines rarely show one)."""
    m = ISBN_RE.search(text or "")
    return re.sub(r"[- ]", "", m.group(1)).upper() if m else None


def build_books(frames: list[dict], stage_root: Path, corrections: list[dict] | None = None,
                fallback_root: Path | None = None, square_mm: float | None = None,
                card_long_mm: float | None = None) -> tuple[list[dict], list[dict], dict]:
    """Pure reconstruction of the inventory from saved stage outputs: per-photo readings + verification +
    catalogue, reconciled into PHYSICAL books across overlapping photos (app/tracking.py), then claimant
    statements. Returns (books, statement_resolutions). `fallback_root` lets a replay read stages it did not
    re-run from the original sweep. Geometry runs locally (cached alignments); no model is called."""
    def stage(kind: str, frame_id: str) -> dict | None:
        for root in (stage_root, fallback_root):
            if root and (rec := store.read_json(root / kind / f"{frame_id}.json")) is not None:
                return rec
        return None

    read_frames, readings, cats, views_read = [], {}, {}, set()
    for f in frames:
        if f.get("status") == "duplicate_view":
            continue                                 # same view as an earlier photo: kept as evidence, not read
        if f.get("role") == "wall":
            continue                                 # a wall photo (marker or page): room geometry only, no books
        rd = stage("read", f["id"])
        if not rd:
            continue
        views_read.add(f["id"])
        cats[f["id"]] = (stage("catalogue", f["id"]) or {}).get("matches", {})
        ver = (stage("verify", f["id"]) or {}).get("results")
        reading = spines.ShelfReading.model_validate(rd["reading"])
        obs_list = []
        for idx, s in enumerate(reading.spines):
            v = ver.get(str(idx)) if ver is not None else None
            obs = {**s.model_dump(mode="json"), "reader": rd["provenance"], "reader_version": rd["version"],
                   "verification": v if v is not None else ("not run" if ver is None else "no text claimed"),
                   "crop_ref": f"crops/{f['id']}/{idx:03d}.jpg", "frame_id": f["id"], "index": idx}
            if v is not None and not v["verified"] and s.legibility.value == "legible":
                obs["legibility"] = "partial"           # the independent crop reading did not support the title
                obs["text_verified"] = False
            else:
                obs["text_verified"] = v["verified"] if v else None
            obs_list.append(obs)
        readings[f["id"]] = obs_list
        read_frames.append({"id": f["id"], "width": f.get("width"), "height": f.get("height")})

    img_dir = (fallback_root or stage_root).parent / "frames"
    card_cache = stage_root / "scale"
    excl = measure.card_exclusions([f["id"] for f in read_frames], img_dir, card_cache, (fallback_root,))
    tr = tracking.track(read_frames, readings, img_dir, stage_root / "align", exclude=excl)
    if stage_root.exists():
        store.write_json(stage_root / "tracking.json", {"frames": tr["frames"], "books": [
            {"id": b["id"], "component": b["component"], "position": b["position"],
             "sightings": [{k: s[k] for k in ("frame_id", "index", "box_plane")} for s in b["sightings"]]} for b in tr["books"]]},
            indent=1)

    books = []
    for pb in tr["books"]:
        best = pb["best"]
        obs = readings[best["frame_id"]][best["index"]]
        ordered = [best] + [s for s in pb["sightings"] if s is not best]
        m = next((cats[s["frame_id"]].get(str(s["index"])) for s in ordered
                  if (cats[s["frame_id"]].get(str(s["index"])) or {}).get("matched")), None)
        m = m or next((cats[s["frame_id"]].get(str(s["index"])) for s in ordered if cats[s["frame_id"]].get(str(s["index"]))), None)
        isbn = next((i for s in ordered if s.get("text_verified") is not False and (i := _isbn_on_spine(s["visible_text"]))), None)
        book = {"id": pb["id"], "frame_id": best["frame_id"], "shelf": f"region-{pb['component']}/row-{pb.get('row', 1)}",
                "position": pb["position"], "position_order": pb.get("order"),
                "status": "unidentified", "title": None, "author": None, "edition": None,
                "isbn": isbn, "isbn_basis": "printed on the spine" if isbn else None, "publisher": obs.get("publisher_text"),
                "spine_height_cm": None, "spine_thickness_cm": None, "id_confidence": None,
                "replacement_cost": None, "used_value": None, "observed": obs, "identification": m,
                "seen_in": sorted({s["frame_id"] for s in pb["sightings"]}),
                "sightings": [{"frame_id": s["frame_id"], "index": s["index"], "visible_text": s["visible_text"],
                               "publisher_text": readings[s["frame_id"]][s["index"]].get("publisher_text"),
                               "legibility": readings[s["frame_id"]][s["index"]]["legibility"],
                               "text_verified": s.get("text_verified"), "box_2d": readings[s["frame_id"]][s["index"]]["box_2d"],
                               "crop_ref": readings[s["frame_id"]][s["index"]]["crop_ref"]} for s in pb["sightings"]],
                "claimant_statements": [], "flags": [], "review_reason": None}
        if m and m.get("matched"):
            book.update(status="identified", title=m["title"], author=", ".join(m.get("authors") or []) or None,
                        id_confidence=m["score"])
        elif m:
            book["review_reason"] = f"no catalogue match ({m.get('reason') or 'best score ' + str(m.get('score'))})"
        elif obs.get("text_verified") is False:
            v = obs.get("verification") if isinstance(obs.get("verification"), dict) else {}
            book["review_reason"] = f"title not confirmed by an independent crop reading (verifier saw {v.get('verifier_text', '')!r})"
        elif obs["legibility"] != "legible":
            book["review_reason"] = f"spine {obs['legibility']}"
        else:
            book["review_reason"] = "no catalogue lookup"
        books.append(book)

    # sizes from the scale card, region by region, only where geometrically valid (app/measure.py)
    poses = {b["id"]: b["observed"].get("pose", "upright") for b in books}
    mres = measure.measure_regions(tr, poses, img_dir, card_cache, square_mm, card_long_mm=card_long_mm,
                                   fallback_roots=(fallback_root,))
    for b in books:
        m = mres["books"].get(b["id"])
        reg = mres["regions"].get(int(b["shelf"].split("/")[0].split("-")[1]), {})
        if m:
            b.update(spine_height_cm=m["spine_height_cm"], spine_thickness_cm=m["spine_thickness_cm"])
            b["measurement"] = {k: m[k] for k in ("basis", "scale_basis", "edge_refined", "frame_id")}
            if m.get("thickness_frames"):
                b["measurement"]["thickness_frames"] = m["thickness_frames"]
        else:
            b["measurement"] = {"withheld": reg.get("withheld_books", {}).get(b["id"]) or reg.get("reason") or "not measured"}
    regions = {f"region-{c}": {k: v for k, v in r.items() if k not in ("photos", "plane_mm")} | {"photos": len(r["photos"])}
               for c, r in mres["regions"].items()}

    # the same work matched on several separate books: genuine copies, or a series name printed on spines?
    by_work: dict[str, list[dict]] = {}
    for b in books:
        if b["status"] == "identified" and b["identification"].get("work_key"):
            by_work.setdefault(b["identification"]["work_key"], []).append(b)
    for group in by_work.values():
        if len(group) > 1:
            for b in group:
                b["flags"].append(f"same title matched on {len(group)} separate books: copies, or only a series name on the spine?")

    # duplicate-view photos count as read views of the photo they duplicate (statements made there apply)
    alias = {f["id"]: f.get("duplicate_of") for f in frames if f.get("status") == "duplicate_view"}
    sts = [{**c, "view_frame_id": alias.get(c.get("view_frame_id"), c.get("view_frame_id"))} for c in (corrections or [])]
    items = build_items(read_frames, stage, tr, mres)
    resolutions = statements.apply(books, sts, views_read, items)
    measured = sum(b["spine_height_cm"] is not None for b in books)
    extras = {"items": items, "regions": regions, "measurement_coverage": {"measured": measured, "books": len(books)},
              "shelf_run_m": round(sum(r.get("shelf_run_cm") or 0 for r in regions.values() if r.get("valid")) / 100, 2)
              if books and measured == len(books) else None}
    return books, resolutions, extras


def card_stage(stage_root: Path, frame_path: Path, frame_id: str, mode: str, *, usage_log: Path | None = None,
               allow_model: bool = True) -> dict:
    """A plain card of bank-card size held flat against the books (no printing needed): the model points at its
    four corners (app/vision/corners.py), and the corners are snapped to the card's edges in the image
    (app/vision/scale.id_card_from_points). Only the snapped corners and the card's standard size define the
    scale; an unclear outline is withheld with the reason. Written to stages/card/<frame>.json."""
    out = stage_root / "card" / f"{frame_id}.json"
    if (old := store.read_json(out)) is not None:
        return old
    rec: dict = {"frame_id": frame_id}
    if mode == "fixture":
        rec["reason"] = "fixture mode: no model"
    else:
        try:
            data = frame_path.read_bytes()
            ans = corners.locate(data, "id_card", usage_log=usage_log, allow_model=allow_model)
            rec.update(model=ans.get("model"), cache=ans.get("cache"), notes=ans.get("notes"))
            pts = {p["label"]: p["point"] for p in ans.get("points", [])}
            labels = corners.LABELS["id_card"]
            if not ans.get("visible") or any(k not in pts for k in labels):
                rec["reason"] = "no bank-card-size card with four visible corners"
            else:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                h, w = img.shape[:2]
                rec.update(scale_vision.id_card_from_points(img, [(pts[k][1] / 1000 * w, pts[k][0] / 1000 * h) for k in labels]))
        except LookupError:
            rec["reason"] = "no saved card location for this photo and model calls are off"
        except Exception as e:
            rec["reason"] = f"card location failed: {type(e).__name__}: {str(e)[:120]}"
    store.write_json(out, rec)
    return rec


A4_MM = (210.0, 297.0)


def paper_stage(stage_root: Path, frame_path: Path, frame_id: str, mode: str, paper_mm, *,
                usage_log: Path | None = None, allow_model: bool = True) -> dict:
    """A sheet of paper of measured size (e.g. a notebook page) stuck flat on a wall: the model points at the page's
    corners, the corners are snapped to its edges (app/vision/scale.paper_from_points), and the page's size gives
    millimetres on the wall's plane. A photo with such a page is a wall photo (main.process_frame checks every photo
    with few spines). paper_mm = (width, height) typed in by the claimant; A4 is assumed (and labelled) if not
    given. Written to stages/paper/<frame>.json; recomputed without a new model call if the size changes."""
    out = stage_root / "paper" / f"{frame_id}.json"
    size = tuple(paper_mm) if paper_mm else A4_MM
    old = store.read_json(out)
    if old is not None and (tuple(old.get("paper_mm") or ()) == tuple(size) or mode == "fixture"):
        return old
    rec: dict = {"frame_id": frame_id, "paper_mm": list(size),
                 "paper_basis": "measured by the claimant" if paper_mm else "not measured: A4 assumed"}
    if mode == "fixture":
        rec["reason"] = "fixture mode: no model"
    else:
        try:
            data = frame_path.read_bytes()
            ans = corners.locate(data, "paper", usage_log=usage_log, allow_model=allow_model)
            rec.update(model=ans.get("model"), cache=ans.get("cache"), notes=ans.get("notes"))
            pts = {p["label"]: p["point"] for p in ans.get("points", [])}
            labels = corners.LABELS["paper"]
            if not ans.get("visible") or any(k not in pts for k in labels):
                rec["reason"] = "no sheet of paper with four visible corners on the wall"
            else:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
                h, w = img.shape[:2]
                rec.update(scale_vision.paper_from_points(img, [(pts[k][1] / 1000 * w, pts[k][0] / 1000 * h)
                                                                for k in labels], size))
        except LookupError:
            rec["reason"] = "no saved page location for this photo and model calls are off"
        except Exception as e:
            rec["reason"] = f"page location failed: {type(e).__name__}: {str(e)[:120]}"
    store.write_json(out, rec)
    return rec


def _reference_on_wall(ans: dict, card: dict, width: int, height: int, factor: float) -> dict | None:
    """Where the marker or page sits on the wall: its centre's share of the way along the floor line, and its height
    above the floor (m). Two photos of the same wall show it at the same spot; another wall's page is usually not."""
    pts = {p["label"]: p["point"] for p in ans.get("points", [])}
    if any(k not in pts for k in ("floor_left", "floor_right")) or not card.get("corners_px"):
        return None
    H = np.array(card["H"], dtype=np.float64)

    def mm(xy):
        v = H @ np.array([xy[0], xy[1], 1.0])
        return v[:2] / v[2] * factor
    fl = mm((pts["floor_left"][1] / 1000 * width, pts["floor_left"][0] / 1000 * height))
    fr = mm((pts["floor_right"][1] / 1000 * width, pts["floor_right"][0] / 1000 * height))
    centre = np.mean([mm(c) for c in card["corners_px"]], axis=0)
    along = fr - fl
    if float(np.dot(along, along)) <= 0:
        return None
    t = float(np.dot(centre - fl, along) / np.dot(along, along))
    normal = np.array([-along[1], along[0]]) / np.linalg.norm(along)
    return {"along": round(t, 3), "height_m": round(abs(float(np.dot(centre - fl, normal))) / 1000, 3)}


def _same_wall(a: dict, b: dict, img_dir: Path) -> str | None:
    """Why two wall measurements are the same wall, or None. Labels (if the claimant gave them) decide alone."""
    if a.get("label") and b.get("label"):
        return "same wall number" if a["label"] == b["label"] else None
    if a.get("component") is not None and a.get("component") == b.get("component"):
        return "same tracking region"
    try:                                  # the walls themselves align (doors, sockets, furniture), pages masked out
        from .vision import align as _align
        ia = _align.decode((img_dir / f"{a['photo']}.jpg").read_bytes())
        ib = _align.decode((img_dir / f"{b['photo']}.jpg").read_bytes())
        grow = lambda c: [((np.float32(c) - np.mean(c, axis=0)) * 1.5 + np.mean(c, axis=0)).tolist()] if c else None
        al = _align.align(ia, ib, exclude_a=grow(a.get("reference_px")), exclude_b=grow(b.get("reference_px")))
        if al.ok and _align.overlap_fraction(al.H, ib.shape, ia.shape) >= 0.3:
            return "the photos align (pages masked out)"
    except Exception:
        pass
    similar = (abs(a["width_m"] - b["width_m"]) <= 0.04 * max(a["width_m"], b["width_m"])
               and abs(a["height_m"] - b["height_m"]) <= 0.04 * max(a["height_m"], b["height_m"]))
    pa, pb = a.get("reference_on_wall"), b.get("reference_on_wall")
    if similar and pa and pb and abs(pa["along"] - pb["along"]) * a["width_m"] <= 0.08 \
            and abs(pa["height_m"] - pb["height_m"]) <= 0.05:
        return "same size, page at the same spot"
    return None


def _distinct_walls(walls: list[dict], img_dir: Path) -> list[list[dict]]:
    """Group wall measurements by physical wall, in the order the walls were first shown. The first photo of each
    wall is used; the others are kept as second chances and evidence."""
    groups: list[list[dict]] = []
    for w in walls:
        for g in groups:
            why = _same_wall(g[0], w, img_dir)
            if why:
                g.append({**w, "why": why})
                break
        else:
            groups.append([w])
    return groups


def _snap_ceiling(image_path: Path, answer: dict) -> dict:
    """Move the model's ceiling point onto the wall-ceiling line: the strongest horizontal edge between a little above
    the model's point and the top of the door frame (practice run 4: the model first chose the door frame's top, then
    a point inside the ceiling; the line where the wall ends lies between)."""
    pts = {p["label"]: list(p["point"]) for p in answer.get("points", [])}
    if not answer.get("visible") or "ceiling_above" not in pts or "floor_below" not in pts:
        return answer
    gray = cv2.imdecode(np.frombuffer(image_path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape[:2]
    cy, cx = pts["ceiling_above"][0] / 1000 * h, pts["ceiling_above"][1] / 1000 * w
    below = pts["door_top"][0] / 1000 * h - 0.03 * h if "door_top" in pts else cy + 0.10 * h
    lo, hi = int(max(2, cy - 0.08 * h)), int(min(h - 2, below))
    if hi <= lo + 3:
        return answer
    x0, x1 = int(max(0, cx - 0.15 * w)), int(min(w, cx + 0.15 * w))
    band = cv2.GaussianBlur(gray[lo:hi, x0:x1], (5, 5), 0).astype(np.float32)
    rows = np.abs(cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
    y = lo + int(np.argmax(rows[2:-2])) + 2
    pts["ceiling_above"][0] = round(y / h * 1000)
    return {**answer, "points": [{"label": k, "point": v} for k, v in pts.items()],
            "ceiling_snapped_from": answer["points"]}


EDGE_MARGIN = 15          # in the model's 0-1000 coordinates: a point this close to the photo's border is not "in view"


def _height_point_at_edge(answer: dict, snapped: dict | None = None, gray=None) -> str | None:
    """Whether the model's floor and ceiling points can be used for a wall height (practice runs, 2026-11-20).
    - floor on the photo's bottom border: the floor is not in the photo;
    - ceiling not above the door top: no ceiling was found (the model put both on the door top; snapping then found
      another edge and the wall came out 1.97 m for 2.27 m);
    - ceiling on the photo's top border: the model pointed into the ceiling or at nothing. Accepted only when the
      snapped point lies on a ceiling seam that meets the side walls (`wall_edge.ceiling_ends`): five saved wall
      photos, found in both with the ceiling in view, in none of the three without (one had given 2.79 m)."""
    points = {p["label"]: p["point"] for p in answer.get("points") or [] if answer.get("visible")}
    ceiling, floor, door = points.get("ceiling_above"), points.get("floor_below"), points.get("door_top")
    if floor and floor[0] >= 1000 - EDGE_MARGIN:
        return "floor not in the photo (the located floor point is on the photo's bottom border)"
    if ceiling and door and ceiling[0] >= door[0] - 5:
        return "ceiling not located above the door (the ceiling line is probably not in the photo)"
    if ceiling and ceiling[0] <= EDGE_MARGIN:
        from .vision.wall_edge import ceiling_ends
        moved = {p["label"]: p["point"] for p in (snapped or {}).get("points") or []}.get("ceiling_above")
        if gray is None or not moved or moved[0] <= EDGE_MARGIN or not ceiling_ends(gray, moved):
            return "ceiling not in the photo (the located ceiling point is on the photo's top border and no ceiling seam was found below it)"
    return None


def spine_cover(reading: dict) -> float:
    """Share of the photo covered by the spine boxes (0-1). A shelf view is mostly spines; three cartons at the foot
    of a door read as three "spines" cover under 1% (books-and-walls practice run, 2026-11-20)."""
    area = sum(max(0, b[2] - b[0]) * max(0, b[3] - b[1]) for s in reading.get("spines") or [] if len(b := s.get("box_2d") or []) == 4)
    return min(1.0, area / 1e6)


PAGE_CROSSCHECK_MAX = 0.15   # eight good wall photos: 3-8%; a page with one corner 10 px off: 28% (2.84 m for 2.27)


def _page_scale_disagreement(answer: dict, page: dict, frame: dict, height_m: float, factor: float) -> float | None:
    """A second, independent height: the page's height in mm over its vertical sides in pixels, times the floor-to-
    ceiling distance in pixels. Cruder (no perspective), but it cannot be thrown off by one bad page corner, which tilts
    the page's perspective and is stretched across the whole wall (practice run 9, 2026-11-20)."""
    pts = {p["label"]: p["point"] for p in answer.get("points") or []}
    q = np.array(page.get("corners_px") or [], dtype=float)
    if len(q) != 4 or "floor_below" not in pts or "ceiling_above" not in pts or not page.get("paper_mm"):
        return None
    side_px = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    if side_px <= 0:
        return None
    simple = (pts["floor_below"][0] - pts["ceiling_above"][0]) / 1000 * frame["height"] * page["paper_mm"][1] / side_px / 1000
    simple *= factor
    return abs(height_m - simple) / simple if simple > 0 else None


FLOOR_OVER_WALL_MAX = 1.05   # the floor between the side walls cannot be wider than the wall at its ceiling corners


def measure_floor_width(image_path, frame, page, factor, *, wall=None, usage_log=None, allow_model=True) -> dict:
    """Measure the visible floor line and cross-check its width against the horizontal page scale."""
    answer = corners.locate(Path(image_path).read_bytes(), "floor_width", usage_log=usage_log, allow_model=allow_model)
    points = {p["label"]: p["point"] for p in answer.get("points") or []}
    if answer.get("visible") and wall and wall.get("plane_px_to_mm"):
        result = _floor_width_on_fitted_plane(answer, wall, frame, page, factor)
        return result or {"ok": False, "reason": "floor corners disagree with the measured wall or paper scale"}
    result = corners.measure(answer, page["H"], frame["width"], frame["height"], "floor_width", factor)
    if not result["ok"]:
        return result
    if page.get("paper_mm") and page.get("corners_px"):
        scale_check = _check_floor_scale(points, frame, page, result["floor_width_m"], factor)
        if scale_check:
            return {"ok": False, "reason": scale_check}
    return {**result, "floor_points_yx_1000": points,
            "model": answer.get("model"), "cache": answer.get("cache")}


def _check_floor_scale(points, frame, page, width_m, factor):
    ends = [points[key] for key in corners.LABELS["floor_width"]]
    if any(any(not EDGE_MARGIN < coordinate < 1000 - EDGE_MARGIN for coordinate in point) for point in ends):
        return "floor corner too close to the photo border"
    p = np.array(page["corners_px"])
    if ends[0][1] >= ends[1][1] or min(point[0] for point in ends) * frame["height"] / 1000 <= max(p[:, 1]):
        return "floor corners are not ordered left to right below the paper"
    span_px = (np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[3])) / 2
    run_px = (np.array(ends[1]) - ends[0]) * [frame["height"] / 1000, frame["width"] / 1000]
    simple = np.linalg.norm(run_px) * page["paper_mm"][0] * factor / (span_px * 1000) if span_px > 0 else 0
    if simple <= 0 or abs(width_m - simple) / simple > PAGE_CROSSCHECK_MAX:
        return "perspective and plain paper scale disagree on floor width"
    return None


def _floor_width_on_fitted_plane(answer, wall, frame, page, factor):
    """Project corroborated floor points onto the horizontal axis of the fitted wall plane."""
    if not wall.get("ceiling_ends_px") or not wall.get("plane_px_to_mm") or not page.get("paper_mm"):
        return None
    labels = corners.LABELS["floor_width"]
    points = {p["label"]: p["point"] for p in answer.get("points") or [] if p["label"] in labels}
    if len(points) != len(labels) or any(len(point) != 2 for point in points.values()):
        return None
    w, h = frame["width"], frame["height"]
    endpoints = [[points[key][1] * w / 1000, points[key][0] * h / 1000] for key in labels]
    floor = wall["height_points_yx_1000"]["floor_below"]
    px = np.float32([*endpoints, *wall["ceiling_ends_px"], [floor[1] * w / 1000, floor[0] * h / 1000]])
    left, right, top_left, top_right, centre = align.warp_points(np.array(wall["plane_px_to_mm"]), px)
    # Near floor level (within 5% of the wall height of the floor point under the page), and not wider than the wall
    # at its ceiling corners: in a straight room skirting and trim only make the floor narrower. Six saved wall photos:
    # 0.85-0.89 m for a 0.90 m tape; one 1.05 m against a 0.97 m wall, withheld. (A plain page-scale check was dropped
    # here: the floor is farther from the camera than the page, so it always reads 15-30% low and refused good photos.)
    span = abs(top_right[0] - top_left[0])
    if span <= 0 or max(abs(left[1] - centre[1]), abs(right[1] - centre[1])) * factor > .05 * wall["height_m"] * 1000:
        return None
    width = float((right[0] - left[0]) * factor / 1000)
    lo, hi = corners.RANGES["floor_width"]["width_m"]
    if not lo <= width <= hi or (wall.get("width_m") and width > FLOOR_OVER_WALL_MAX * wall["width_m"]):
        return None
    return {"ok": True, "floor_width_m": round(width, 3), "floor_points_yx_1000": points,
            "basis": "floor corners checked against the measured wall junctions and the page scale",
            "model": answer.get("model"), "cache": answer.get("cache")}


def measure_surface(image_path, frame, kind, card, factor, *, usage_log=None, allow_model=True):
    answer = corners.locate(image_path.read_bytes(), kind, usage_log=usage_log, allow_model=allow_model)
    if kind == "wall_height":
        snapped = _snap_ceiling(Path(image_path), answer)
        cut = _height_point_at_edge(answer, snapped, cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE))
        if cut:
            return answer, {"ok": False, "reason": cut}
        answer = snapped
    result = corners.measure(answer, card["H"], frame["width"], frame["height"], kind, factor)
    if kind == "wall_height" and result["ok"]:
        from .vision.wall_edge import ceiling_ends, wall_plane
        points = {p["label"]: p["point"] for p in answer["points"]}
        result["height_points_yx_1000"] = {k: points[k] for k in ("floor_below", "ceiling_above")}
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        ends = ceiling_ends(gray, points["ceiling_above"])
        fit = wall_plane(gray, ends, points["floor_below"], card) if ends and card.get("corners_px") else None
        if fit is not None:
            height = corners.measure(answer, fit, frame["width"], frame["height"], kind, factor)
            projected = fit @ np.c_[ends, [1, 1]].T
            if projected[2, 0] * projected[2, 1] > 0:
                mm = projected[:2] / projected[2]
                width_m = np.linalg.norm(mm[:, 1] - mm[:, 0]) * factor / 1000
                lo, hi = corners.RANGES["wall"]["width_m"]
                if height["ok"] and lo <= width_m <= hi:
                    result.update(height, width_m=round(float(width_m), 3), ceiling_ends_px=ends, plane_px_to_mm=fit.tolist(),
                                  width_basis="ceiling junctions and page scale constrained by architectural lines")
        # checked on the final height: the architectural-line fit can correct a page outline that is slightly off
        off = _page_scale_disagreement(answer, card, frame, result["height_m"], factor)
        if off is not None and off > PAGE_CROSSCHECK_MAX:
            return answer, {"ok": False, "reason": f"page outline unreliable: the height from the page's perspective "
                                                    f"({result['height_m']:.2f} m) and from its plain scale disagree by "
                                                    f"{off:.0%}; withheld"}
    return answer, result


def room_stage(stage_root: Path, frames: list[dict], mode: str, *, square_mm: float | None = None,
               turns: list[str] | None = None, usage_log: Path | None = None, allow_model: bool = True,
               card_long_mm: float | None = None, paper_mm=None, img_dir: Path | None = None) -> dict:
    """Walls and shelving units measured on their own planes (card + located corners), then room geometry.
    Wall photos are those with the wall marker or a page on the wall (found automatically while capturing).
    Every wall photo is measured, then photos of the SAME wall are grouped (_distinct_walls): same tracking region,
    or the photos align once the pages are masked out, or the same size with the page at the same spot on the wall.
    Without a printed wall marker, a wall photo is scaled by a sheet of paper on the wall (paper_stage).
    Written to stages/room.json."""
    img_dir = img_dir or stage_root.parent / "frames"
    tr_path = stage_root / "tracking.json"
    comp_of = {k: v["component"] for k, v in json.loads(tr_path.read_text(encoding="utf-8"))["frames"].items()} if tr_path.exists() else {}
    walls, units, details, seen, heights_only, floor_widths = [], [], [], set(), [], []
    known_walls = {f["id"]: f for f in frames if f.get("role") == "wall" or f.get("role_hint") == "wall"
                   or (store.read_json(stage_root / "paper" / f"{f['id']}.json") or {}).get("H")}
    alternatives = {}
    for f in frames:
        triage = f.get("triage") or {}
        anchor = known_walls.get(f.get("covered_by") or f.get("duplicate_of") or triage.get("compared_with"))
        if (anchor and f["id"] not in known_walls and f.get("status") in {"covered", "duplicate_view"}
                and (not f.get("sha256") or f["sha256"] != anchor.get("sha256"))):
            alternatives.setdefault(anchor["id"], []).append(f)
    # A shifted still can expose the missing ceiling or floor while overlapping most of the earlier photo.
    retry = {f["id"]: anchor for anchor, group in alternatives.items()
             for f in sorted(group, key=lambda f: (f["status"] != "covered", -(f.get("overlap") or 0)))[:2]}
    complete = set()
    for f in frames:
        fid = f["id"]
        anchor = retry.get(fid)
        wall_candidate = fid in known_walls or anchor is not None
        reading = store.read_json(stage_root / "read" / f"{fid}.json")
        if anchor in complete or (not wall_candidate and (f.get("status") == "duplicate_view" or reading is None)):
            continue
        label = f.get("wall_label") or (known_walls[anchor].get("wall_label") if anchor else None)
        if label and ("wall", f"wall {label}") in seen:
            continue                                        # this wall is already measured: no further model calls
        image = img_dir / f"{fid}.jpg"
        card = measure.card_in_photo(stage_root / "scale", img_dir, fid)
        if (not card or card.get("kind") == "id_card") and wall_candidate:
            page = paper_stage(stage_root, image, fid, mode, paper_mm,
                               usage_log=usage_log, allow_model=allow_model)
            card = page if page.get("H") else None
            if not card:
                details.append({"photo": f["id"], "kind": "wall", "ok": False, "reason": page.get("reason")})
        if not card:
            continue
        n_spines = len((reading or {}).get("reading", {}).get("spines", []))
        if card.get("kind") == "id_card" and n_spines < 3:
            continue              # a bank-card-size card is far too small to measure a wall from across the room
        # a page on the wall in a photo already judged a wall photo (few spines, or "spines" covering little of it)
        kind = "wall" if card.get("kind") in ("wall_marker", "paper") or wall_candidate else ("unit" if n_spines >= 3 else "wall")
        factor = measure.size_factor(card, square_mm, card_long_mm)
        key = (kind, f"wall {label}" if label else comp_of.get(fid, fid))
        if key in seen:
            continue
        if mode == "fixture":
            details.append({"photo": f["id"], "kind": kind, "ok": False, "reason": "fixture mode: no corner location"})
            continue
        try:
            ans, m = measure_surface(image, f, kind, card, factor,
                                     usage_log=usage_log, allow_model=allow_model)
        except Exception as e:
            ans, m = {}, {"ok": False, "reason": f"corner location failed: {type(e).__name__}"}
        details.append({"photo": f["id"], "kind": kind, **m, "model": ans.get("model"), "cache": ans.get("cache"),
                        "reference": card.get("kind")})
        if kind == "wall" and not m["ok"]:         # the wall's ends are not in view: its height above the floor still is
            try:
                ans_h, m_h = measure_surface(image, f, "wall_height", card, factor,
                                             usage_log=usage_log, allow_model=allow_model)
                details.append({"photo": f["id"], "kind": "wall_height", **m_h, "model": ans_h.get("model"),
                                "cache": ans_h.get("cache"), "reference": card.get("kind")})
                if m_h.get("width_m"):
                    m = m_h
                elif m_h["ok"]:
                    heights_only.append({"height_m": m_h["height_m"], "photo": f["id"]})
            except Exception as e:
                details.append({"photo": f["id"], "kind": "wall_height", "ok": False,
                                "reason": f"height location failed: {type(e).__name__}"})
        fw = None
        if kind == "wall" and card.get("kind") == "paper":
            try:
                # A visible floor and reliable paper can establish width when the ceiling is cropped out.
                fw = measure_floor_width(image, f, card, factor, wall=m, usage_log=usage_log, allow_model=allow_model)
            except Exception as e:
                fw = _floor_width_on_fitted_plane(ans, m, f, card, factor)
                if fw is None:
                    fw = {"ok": False, "reason": f"floor width location failed: {type(e).__name__}"}
            details.append({"photo": fid, "kind": "floor_width", "reference": "paper", **fw})
            if fw["ok"]:
                floor_widths.append((fid, fw["floor_width_m"]))
        if m["ok"]:
            if kind == "wall" and (fw is None or fw["ok"]):
                complete.add(anchor or fid)
            if not m.get("ceiling_ends_px"):
                seen.add(key)
            if kind == "wall":
                walls.append({"width_m": m["width_m"], "height_m": m["height_m"], "photo": f["id"],
                              "from_ceiling": bool(m.get("ceiling_ends_px")),
                              "label": label, "component": comp_of.get(fid, comp_of.get(anchor)),
                              "reference_on_wall": _reference_on_wall(ans, card, f["width"], f["height"], factor) if ans.get("visible") else None,
                              "reference_px": card.get("corners_px")})
            else:
                units.append({"width_m": m["width_m"], "height_m": m["height_m"], "photo": f["id"]})
    groups = _distinct_walls(walls, img_dir)
    for g in groups:
        details.append({"wall": g[0]["photo"], "same_wall_photos": [w["photo"] for w in g], "why": [w.get("why") for w in g[1:]]})
    walls = []
    for group in groups:
        full = next((w for w in group if not w["from_ceiling"]), None)
        if full:
            walls.append(full)
            continue
        widths = [w["width_m"] for w in group]
        heights = [w["height_m"] for w in group]
        if any(np.ptp(values) > 0.10 * np.median(values) for values in (widths, heights)):
            details.append({"photo": group[0]["photo"], "kind": "wall", "ok": False,
                            "reason": "repeated ceiling-edge measurements disagree by over 10%"})
            continue
        walls.append({"photo": group[0]["photo"], "width_m": float(np.median(widths)),
                      "height_m": float(np.median(heights))})
    result = {**room.assemble(walls, units, turns, heights_only=heights_only), "measurements": details}
    # Adjacent walls can have different widths. Preserve the first supported floor span and its source.
    width_photo, measured_width = floor_widths[0] if floor_widths else (None, None)
    result["floor_width_m"] = round(measured_width, 2) if measured_width is not None else None
    if width_photo:
        result["floor_width_photo"] = width_photo
        result["supporting_photos"] = sorted(set(result["supporting_photos"]) | {width_photo})
    if result.get("width_m") is None and result["floor_width_m"]:
        # one wall photographed (a hallway's end wall): the room's width is the floor's width along that wall
        result["width_m"] = result["floor_width_m"]
        result["width_basis"] = "floor width along the wall photographed"
    measured = {w["photo"] for w in walls}
    for group in groups:
        if any(w["photo"] in measured for w in group):
            result["supporting_photos"] = sorted(set(result["supporting_photos"]) | {w["photo"] for w in group})
    pages = [m for m in details if m.get("ok") and m.get("reference") == "paper"]
    if pages:
        size = tuple(paper_mm) if paper_mm else A4_MM
        result["scale_method"] = (f"a sheet of paper ({size[0]:g} x {size[1]:g} mm, "
                                  f"{'measured by the claimant' if paper_mm else 'A4 assumed, not measured'}) stuck "
                                  "flat on each wall; page and wall corners located in the photo, page edges refined; "
                                  "planar homography (no depth sensor)")
    if any(w.get("ceiling_ends_px") for w in details):
        result["scale_method"] += "; ceiling-edge measurements use architectural lines to constrain perspective"
    store.write_json(stage_root / "room.json", result, indent=1)
    return result


def items_stage(stage_root: Path, frame_path: Path, frame_id: str, mode: str, *, usage_log: Path | None = None,
                allow_model: bool = True, max_retries: int = 3) -> dict:
    """Non-book items in one photo (app/vision/items.py). Fixture mode has no recorded items: empty, labelled."""
    t0 = time.monotonic()
    if mode == "fixture":
        out = {"items": [], "provenance": {"cache": "fixture", "note": "no recorded item detection"}}
    else:
        out = items_vision.detect(frame_path.read_bytes(), usage_log=usage_log, allow_model=allow_model,
                                  max_retries=max_retries)
    return _write(stage_root / "items" / f"{frame_id}.json", {"stage": "items", "frame_id": frame_id, "mode": mode,
                  "completed_at": store.now_iso(), "duration_s": round(time.monotonic() - t0, 3), **out})


CARD_ITEM = re.compile(r"\b(?:id|identification|identity|campus|student|university|credit|debit|bank|gift|loyalty|"
                       r"membership|library|key)\s+card\b", re.I)


def build_items(read_frames: list[dict], stage, tr: dict, mres: dict) -> list[dict]:
    """Items from every photo, merged across overlapping photos of the same region (same category and the same
    place on the shared plane). Dimensions only for shelving on a validly scaled plane; otherwise null + reason."""
    import numpy as np
    from .vision import align as _align
    found = []
    def inside(a, b) -> float:                 # share of box a (x0, y0, x1, y1) that lies inside box b
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))

    for f in read_frames:
        rec = stage("items", f["id"])
        if not rec:
            continue
        place = tr["frames"].get(f["id"])
        H = np.array(place["H"]) if place else np.eye(3)
        aids = [r["corners_px"] for r in (stage("card", f["id"]), stage("paper", f["id"])) if r and r.get("H")]
        aid_boxes = [(min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c)) for c in aids]
        for k, it in enumerate(rec["items"]):
            box = it.get("box_2d")
            if not (isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
                # Recording attempt 2 (2026-11-20): the item model returned a box with 3 numbers; unpacking it crashed every
                # later inventory rebuild, so three wall photos were marked failed and the wall was never measured.
                continue
            ymin, xmin, ymax, xmax = box
            px = (xmin / 1000 * f["width"], ymin / 1000 * f["height"], xmax / 1000 * f["width"], ymax / 1000 * f["height"])
            if any(inside(px, b) >= 0.6 for b in aid_boxes):
                continue                       # the measuring card or the wall page itself, not a claim item
            if CARD_ITEM.search(it.get("description") or ""):
                continue                       # an ID, bank or gift card: the measuring card or a personal document
            found.append({**it, "frame_id": f["id"], "index": k, "component": place["component"] if place else None,
                          "box_px": px, "box_plane": _align.warp_box(H, px)})
    items = []
    for it in found:
        same = next((x for x in items if x["category"] == it["category"] and x["component"] == it["component"]
                     and min(tracking.overlap(x["box_plane"], it["box_plane"])) >= 0.5), None)
        sighting = {"frame_id": it["frame_id"], "index": it["index"], "box_2d": it["box_2d"]}
        if same:
            same["seen_in"] = sorted(set(same["seen_in"]) | {it["frame_id"]})
            same["sightings"].append(sighting)
            if it["confidence"] > same["confidence"]:
                same.update({k: it[k] for k in ("description", "material", "brand_model", "confidence", "frame_id")})
            continue
        items.append({"id": f"it-{len(items) + 1:04d}", "category": it["category"], "description": it["description"],
                      "brand_model": it.get("brand_model"), "material": it.get("material"), "frame_id": it["frame_id"],
                      "component": it["component"], "box_plane": it["box_plane"], "confidence": it["confidence"],
                      "seen_in": [it["frame_id"]], "sightings": [sighting], "claimant_statements": [],
                      "dimensions_cm": None, "dimensions_basis": "no metric scale valid for this object"})
    for it in items:
        reg = mres["regions"].get(it["component"]) if it["component"] else None
        if it["category"] == "shelving" and reg and reg.get("valid") and reg.get("plane_mm"):
            m = scale_vision.measure_box(np.array(reg["plane_mm"]), it["box_plane"], "upright")
            it["dimensions_cm"] = {"w": m["spine_thickness_cm"], "h": m["spine_height_cm"], "d": None}
            it["dimensions_basis"] = "front measured on the scale card's plane (depth not measurable from the front)"
        it.pop("box_plane", None)
    return items
