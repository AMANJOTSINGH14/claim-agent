"""FastAPI app: sweep lifecycle (start → locale → frames → live inventory → finish → packet).

Run:  .venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
Modes: "live" uses Gemini + Open Library; "fixture" replays recorded test data with no network,
and is labelled FIXTURE in the UI, the JSON packet and the report.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import mimetypes
import json
import logging
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, live, measure, packet, pipeline, statements, store
from .pricing import books as books_pricing
from .pricing import items as items_pricing
from .vision import align, scale

STATIC = Path(__file__).parent / "static"
# Windows can map .js to text/plain via the registry; AudioWorklet modules then fail to load
# ("MIME type mismatch", found 2026-11-19), which silently disables the microphone.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
FIXTURE_IMAGE = config.ROOT / "tests" / "fixtures" / "images" / "commons_blyton_shelf.jpg"
MAX_FRAME_BYTES = 15 * 1024 * 1024
MAX_PENDING_FRAMES = 40               # stills waiting to be read; every saved still is kept as evidence
ACCESS_CODE = os.getenv("LCCA_ACCESS_CODE", "").strip()   # optional: required to start a sweep when serving on a LAN
LOCALES = {"US": "USD", "GB": "GBP", "CA": "CAD", "AU": "AUD", "IE": "EUR", "DE": "EUR", "IN": "INR"}
PRICING_CONFIGURED = {"US", "GB"}     # markets whose retailers were checked in Step 1.3

log = logging.getLogger("lcca.main")
app = FastAPI(title="Library Contents Claim Agent")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def _fresh_page_code(request: Request, call_next):
    """The page and its scripts are revalidated on every load, so a phone never keeps running an old app.js
    (seen 2026-11-19: a link with sizes did nothing because Safari reused the previous script)."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response
_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="frames")   # model RPM caps are enforced in app/gemini.py
_items_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="items")
_triage_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="triage")   # one thread: decisions in capture order
BACKLOG_GUIDE = 4                     # photos queued or reading before the agent asks the claimant to slow down
_price_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="prices")
_prewarmed: dict[str, dict] = {}         # sweep -> (market, edition evidence) -> local price future


def _prewarm_prices(state: dict) -> None:
    """Fetch prices for newly identified works while the claimant is still walking (fills the cache), so
    Finish mostly reuses cached, dated offers instead of waiting on retailer pages."""
    if state.get("country") not in books_pricing.RETAILERS or state["mode"] == "fixture":
        return
    with store.lock(state["id"]):
        seen = _prewarmed.setdefault(state["id"], {})
        for b in state["books"]:
            if b["status"] != "identified" or not (b.get("identification") or {}).get("work_key"):
                continue
            key = (state["country"], books_pricing.lookup_key(b))
            if key not in seen:
                seen[key] = _price_pool.submit(books_pricing.value_book, b, state["country"])
_finishers: dict[str, threading.Thread] = {}


# ---------- helpers ----------
def cookie_name(sweep_id: str) -> str:
    return f"lcca_{sweep_id.replace('-', '_')}"


def owned(sweep_id: str, request: Request) -> dict:
    try:
        state = store.load(sweep_id)
    except KeyError:
        raise HTTPException(404, "Sweep not found")
    token = request.headers.get("x-sweep-token") or request.cookies.get(cookie_name(sweep_id))
    if not store.owner_ok(state, token):
        raise HTTPException(404, "Sweep not found")
    return state


def public_state(state: dict) -> dict:
    return {k: v for k, v in state.items() if k not in ("owner_sha256",)} | {
        "pending_frames": sum(f["status"] in ("queued", "reading") for f in state["frames"]),
        "pricing_configured": state.get("country") in PRICING_CONFIGURED if state.get("country") else None}


def _image_size(data: bytes) -> tuple[int | None, int | None]:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return (None, None) if img is None else (img.shape[1], img.shape[0])


def apply_locale(sweep_id: str, country: str, via: str) -> dict:
    country = (country or "").strip().upper()
    if country not in LOCALES:
        return {"ok": False, "error": "unsupported country", "supported": sorted(LOCALES)}
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        state.update(country=country, currency=LOCALES[country])
        store.event(state, "locale_confirmed", country=country, currency=LOCALES[country], via=via)
        store.save(state)
    return {"ok": True, "country": country, "currency": LOCALES[country], "pricing_configured": country in PRICING_CONFIGURED}


def inventory_summary(sweep_id: str) -> dict:
    s = store.load(sweep_id)
    books = [b for b in s["books"] if not b.get("excluded")]
    quotes = []
    with store.lock(sweep_id):
        for book in books:
            valuation = (s.get("valuations") or {}).get("by_book", {}).get(book["id"])
            if valuation is None:
                future = _prewarmed.get(sweep_id, {}).get((s.get("country"), books_pricing.lookup_key(book)))
                if future and future.done() and not future.cancelled() and future.exception() is None:
                    valuation = future.result()
            quote = (valuation or {}).get("replacement_cost")
            if quote:
                quotes.append({"title": book.get("title"), **{k: quote.get(k) for k in
                              ("amount", "currency", "source", "url", "retrieved_at", "converted")}})
    return {"frames_saved": len(s["frames"]), "frames_still_reading": sum(f["status"] in ("queued", "reading") for f in s["frames"]),
            "frames_skipped_same_view": sum(f["status"] == "duplicate_view" for f in s["frames"]),
            "frames_kept_as_evidence_only": sum(f["status"] == "covered" for f in s["frames"]),
            "books_seen": len(books), "books_identified": sum(b["status"] == "identified" for b in books),
            "book_replacement_quotes": quotes,
            "books_excluded_by_claimant": len(s["books"]) - len(books),
            "spines_unreadable": sum(b["observed"]["legibility"] == "illegible" for b in books),
            "note": "Provisional: counts change until Finish as photos are read and matched across views."}


def _notify_agent(sweep_id: str, text: str) -> None:
    bridge = live.active(sweep_id)
    if bridge:
        asyncio.run_coroutine_threadsafe(bridge.notify(text), bridge.loop)


def _guide(sweep_id: str, key: str, text: str) -> None:
    """Camera guidance for the agent to say (rate-limited inside the bridge)."""
    bridge = live.active(sweep_id)
    if bridge:
        asyncio.run_coroutine_threadsafe(bridge.guide(key, text), bridge.loop)


def rebuild(state: dict) -> None:
    state["books"], state["statement_status"], state["inventory"] = pipeline.build_books(
        state["frames"], store.sweep_dir(state["id"]) / "stages", state.get("corrections"),
        square_mm=state.get("scale_square_mm"), card_long_mm=state.get("scale_card_long_mm"))
    state["items"] = state["inventory"].pop("items", [])


DUPLICATE_VIEW_OVERLAP = 0.85    # a still that is >=85% the same view as the last read one is kept but not read
SKIP_OVERLAP = 0.6               # >=60% covered by the last read still (<=40% new): kept as evidence, not read
BRIDGE_OVERLAP = 0.3             # a read still overlapping the last read one by <30%: read the covered still between
CLOSER_VIEW = 1.3                # a mostly-seen still showing the books >=1.3x closer is read (more legible detail)
WALL_SPINE_COVER = 0.10         # "spines" covering under 10% of a photo: check it for a page on a wall
VIEW_CHANGED = 0.03              # a mostly-seen still where >=3% of the view changed (a hand / card came or went) is read


STATEMENT_PHOTO_WAIT_S = 6       # a statement made with no matching photo attaches to the next photo only within 6 s
VIEW_MATCH_OVERLAP = 0.3


def _view_on_camera(sweep_id: str, frames: list[dict], live_frame: bytes | None) -> tuple[str | None, str]:
    """Which saved photo shows what is on camera now? A photo from the last 8 s, else the recent photo that
    the latest light live frame lines up with (ORB + RANSAC). Never guesses beyond that."""
    recent = [f for f in frames if time.time() - f.get("received_epoch", 0) <= 8]
    if recent:
        return recent[-1]["id"], "photo taken within 8 s"
    if live_frame:
        d = store.sweep_dir(sweep_id)
        live_img = align.decode(live_frame)
        best = (0.0, None)
        for f in frames[-4:]:
            a = align.align(align.decode((d / "frames" / f"{f['id']}.jpg").read_bytes()), live_img)
            if a.ok:
                ov = align.overlap_fraction(a.H, live_img.shape, (f.get("height") or 1, f.get("width") or 1))
                best = max(best, (ov, f["id"]), key=lambda x: x[0])
        if best[1] and best[0] >= VIEW_MATCH_OVERLAP:
            return best[1], f"live camera frame matched this photo (overlap {best[0]:.2f})"
    return None, "no photo matches the current view yet"


def record_statement(sweep_id: str, kind: str, said: str, hint: str = "", via: str = "voice",
                     target_id: str | None = None, live_frame: bytes | None = None) -> dict:
    """Store a claimant statement against the current view (or an explicit target) and say where it applies."""
    if kind not in statements.KINDS:
        return {"ok": False, "error": f"unknown kind; use one of {sorted(statements.KINDS)}"}
    frames = [f for f in store.load(sweep_id)["frames"] if f["status"] != "duplicate_view"]
    view, why = (None, "explicit target") if target_id else _view_on_camera(sweep_id, frames, live_frame)
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        st = {"id": f"st-{len(state.get('corrections', [])) + 1:04d}", "at": store.now_iso(), "kind": kind,
              "said": said[:500], "target_hint": (hint or "")[:200], "via": via, "source": "claimant",
              "target_id": target_id, "view_frame_id": view, "view_basis": why,
              "awaiting_view": not view and not target_id, "awaiting_until": time.time() + STATEMENT_PHOTO_WAIT_S}
        ambiguous = {r["statement_id"] for r in state.get("statement_status", []) if r["status"] == "ambiguous"}
        for prev in reversed(state.get("corrections", [])):       # a clarification replaces an ambiguous claim
            if hint and prev["kind"] == kind and not prev.get("superseded_by") and prev["id"] in ambiguous:
                prev["superseded_by"] = st["id"]
                st["view_frame_id"] = st["view_frame_id"] or prev.get("view_frame_id")
                break
        state.setdefault("corrections", []).append(st)
        rebuild(state)
        store.event(state, "statement", statement_id=st["id"], statement_kind=kind, via=via)
        store.save(state)
    if view and next((f for f in state["frames"] if f["id"] == view), {}).get("status") == "covered":
        _promote(sweep_id, view, "a claimant statement refers to this view")
    r = next(x for x in state["statement_status"] if x["statement_id"] == st["id"])
    names = {b["id"]: (b.get("title") or b["observed"].get("title_text") or b["id"]) for b in state["books"]}
    out = {"ok": True, "statement_id": st["id"], "recorded_words": st["said"], "status": r["status"]}
    if r["status"] == "ambiguous":
        out["ask_the_claimant"] = "Which one do you mean? I can see: " + "; ".join(r["candidates"])
    elif r["status"] == "attached":
        out["applies_to"] = [names.get(t, t) for t in r["targets"]][:12]
        out["count"] = len(r["targets"])
    else:
        out["note"] = ("Recorded; the app will take a photo of the current view now." if st["awaiting_view"] else
                       "Recorded against what is on camera now; it will apply once that photo has been read.")
    return out


def _end_call(sweep_id: str) -> None:
    bridge = live.active(sweep_id)
    if bridge:
        bridge.closed = True
        asyncio.run_coroutine_threadsafe(bridge.ws.close(code=1000), bridge.loop)


# ---------- frame processing (background) ----------
def _promote(sweep_id: str, frame_id: str, why: str) -> None:
    """Read a still that triage kept as evidence only."""
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        f = next((x for x in state["frames"] if x["id"] == frame_id), None)
        if not f or f["status"] != "covered":
            return
        f.update(status="queued", role="read", promoted=why)
        store.event(state, "covered_frame_read", frame_id=frame_id, why=why)
        store.save(state)
    _pool.submit(process_frame, sweep_id, frame_id)


def _scale_reference(path: Path) -> str | None:
    """"charuco" (shelf card), "wall_marker", or None."""
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    found = scale.detect(img) if img is not None else None
    return found.get("kind") if found else None


def triage(sweep_id: str, frame_id: str) -> None:
    """Decide, in capture order, whether a new still is read by the models or kept as evidence only.
    Compared with the LAST READ still (ORB + RANSAC):
    - >= 85% the same view: duplicate_view (the agent asks them to move on);
    - >= 60% covered (<= 40% new): covered, kept as evidence and not read;
    - otherwise read. If it overlaps the last read still by < 30%, the latest covered still in between is read
      first, so the walk stays connected and nothing between the two is lost. At Finish the last covered still
      after the last read one is read too (the end of a pan).
    A still is always read when it shows the scale card or wall marker (measurement needs it) or when a claimant
    statement refers to it. A mostly-seen still is also read when it shows the books noticeably closer (the agent
    asks for that when spines are unreadable), when the scale card hid some books in the last read still, or when
    part of the view clearly changed: a hand holding a plain bank-card-size card arrived or left (that card is only
    found later by a model, so triage cannot see it directly). A still with the WALL marker is a wall view: room
    geometry and items only, no spine reading. Free-tier requests per minute are the bottleneck; this keeps them
    for new views."""
    d = store.sweep_dir(sweep_id)
    path = d / "frames" / f"{frame_id}.jpg"
    decision, overlap, inliers, why, ref, role = "read", None, None, "new view", None, "read"
    closer = marker = changed = None
    try:
        state = store.load(sweep_id)
        ref = next((f for f in reversed(state["frames"]) if f["id"] < frame_id and f.get("role") == "read"), None)
        marker = _scale_reference(path)
        me = next((x for x in state["frames"] if x["id"] == frame_id), {})
        if marker == "wall_marker":
            role, why = "wall", "wall view (wall marker): room geometry and items only"
        elif me.get("role_hint") == "wall":
            role, why = "wall", f"wall {me.get('wall_label') or ''} photo (marked by the claimant): room geometry and items only"
        elif me.get("role_hint") == "clean_row":
            why = "claimant requested a clear shelf photo after removing the card"
        elif ref is None:
            why = "first photo"
        else:
            a_img = align.decode((d / "frames" / f"{ref['id']}.jpg").read_bytes())
            b_img = align.decode(path.read_bytes())
            al = align.align(a_img, b_img)
            overlap = round(align.overlap_fraction(al.H, b_img.shape, a_img.shape), 3) if al.ok else 0.0
            closer = round(align.magnification(al.H, b_img.shape, a_img.shape), 2) if al.ok else None
            inliers = al.inliers
            if overlap >= SKIP_OVERLAP:
                changed = round(align.changed_share(al.H, b_img, a_img), 3)
                if any(c.get("view_frame_id") == frame_id for c in state.get("corrections", [])):
                    why = "a claimant statement refers to this view"
                elif marker:
                    why = "scale card in view"
                elif closer and closer >= CLOSER_VIEW:
                    why = f"closer view ({closer}x): more detail of books already seen"
                elif (ref.get("triage") or {}).get("scale_ref") == "charuco":
                    why = "the scale card hid some books in the last read photo"
                elif changed >= VIEW_CHANGED:
                    why = f"part of the view changed ({changed:.0%}): a hand, the card or an object came or went"
                elif measure.card_view_changed(a_img, b_img, al.H, store.read_json(d / "stages" / "card" / f"{ref['id']}.json")):
                    why = "the part of the previous photo covered by the ID card changed"
                else:
                    decision = "duplicate_view" if overlap >= DUPLICATE_VIEW_OVERLAP else "covered"
    except Exception as e:      # never lose a photo to triage: read it
        decision, why = "read", f"triage failed ({type(e).__name__}); read to be safe"
    bridge = None
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        f = next(x for x in state["frames"] if x["id"] == frame_id)
        f["triage"] = {"compared_with": ref["id"] if ref else None, "overlap": overlap, "inliers": inliers,
                       "closer": closer, "changed": changed, "scale_ref": marker, "decision": decision, "why": why}
        if decision == "read" and role == "wall":
            f["role"] = "wall"
        elif decision == "read":
            f["role"] = "read"
            if ref is not None and (overlap or 0.0) < BRIDGE_OVERLAP:
                bridge = next((x["id"] for x in reversed(state["frames"])
                               if ref["id"] < x["id"] < frame_id and x["status"] == "covered"), None)
        elif decision == "duplicate_view":
            f.update(status="duplicate_view", duplicate_of=ref["id"], overlap=overlap, inliers=inliers)
            rebuild(state)                       # statements made on this view now apply to the photo it repeats
            store.event(state, "duplicate_view", frame_id=frame_id, of=ref["id"], overlap=overlap)
        else:
            f.update(status="covered", covered_by=ref["id"], overlap=overlap, inliers=inliers)
            store.event(state, "covered", frame_id=frame_id, by=ref["id"], overlap=overlap)
        store.save(state)
    if bridge:
        _promote(sweep_id, bridge, "bridge: the next photo jumped ahead of the last read one")
    if decision == "read":
        _pool.submit(process_frame, sweep_id, frame_id)
    elif decision == "duplicate_view":
        _guide(sweep_id, "same_view", "The camera has shown the same view for a while and it is already captured. "
                                      "Ask them to move on to the next part of the shelf.")


def _read_tail(sweep_id: str) -> None:
    """At Finish: the end of the last pan may only be in a covered still; read the latest one."""
    state = store.load(sweep_id)
    last_read = max((f["id"] for f in state["frames"] if f.get("role") == "read"), default="")
    tail = [f["id"] for f in state["frames"] if f["id"] > last_read and f["status"] == "covered"]
    if tail:
        _promote(sweep_id, tail[-1], "end of the walk: the last view had no read photo")


def _provider_log(d: Path, records: list[dict]) -> None:
    with (d / "provider_log.jsonl").open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"at": store.now_iso(), **r}, ensure_ascii=False) + "\n")


def process_frame(sweep_id: str, frame_id: str) -> None:
    """Read one still. Runs in a worker thread, where an exception would vanish silently and leave the photo
    "reading" forever (practice run 7): any crash marks the photo failed with the reason and is logged."""
    try:
        _process_frame(sweep_id, frame_id)
    except Exception as e:
        log.exception("processing %s/%s crashed", sweep_id, frame_id)
        try:
            with store.lock(sweep_id):
                state = store.load(sweep_id)
                frame = next(f for f in state["frames"] if f["id"] == frame_id)
                if frame["status"] in ("queued", "reading"):
                    frame.update(status="failed", error=f"internal error: {type(e).__name__}: {str(e)[:160]}")
                    store.event(state, "frame_crashed", frame_id=frame_id, error=f"{type(e).__name__}: {str(e)[:160]}")
                    store.save(state)
        except Exception:
            log.exception("could not mark %s/%s as failed", sweep_id, frame_id)


def _process_frame(sweep_id: str, frame_id: str) -> None:
    d = store.sweep_dir(sweep_id)
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        next(f for f in state["frames"] if f["id"] == frame_id)["status"] = "reading"
        store.save(state)
    t0 = time.monotonic()
    rd = None
    auto_wall = False          # set when a page on a wall is found in this photo
    # item detection does not depend on the spine reading: run it alongside (it may use the second model)
    items_job = _items_pool.submit(pipeline.items_stage, d / "stages", d / "frames" / f"{frame_id}.jpg", frame_id,
                                   state["mode"], usage_log=d / "usage.jsonl", max_retries=config.CAPTURE_MAX_RETRIES)
    captured = next(f for f in state["frames"] if f["id"] == frame_id)
    wall_view = captured.get("role") == "wall"
    wall_feedback = None
    try:
        rd = pipeline.read_stage(d / "stages", d / "frames" / f"{frame_id}.jpg", frame_id, state["mode"],
                                 usage_log=d / "usage.jsonl", wall_view=wall_view, max_retries=config.CAPTURE_MAX_RETRIES)
        try:
            vr = pipeline.verify_stage(d / "stages", d / "frames" / f"{frame_id}.jpg", rd, state["mode"],
                                       usage_log=d / "usage.jsonl", max_retries=config.CAPTURE_MAX_RETRIES)
        except Exception as e:     # verification unavailable: keep going, books stay unverified (flagged)
            vr = None
            store.event(state, "verify_failed", frame_id=frame_id, error=f"{type(e).__name__}: {str(e)[:120]}")
        cat = pipeline.catalogue_stage(d / "stages", rd, offline=state["mode"] == "fixture", verify_record=vr)
        if not wall_view and state["mode"] != "fixture" and (len(rd["reading"]["spines"]) < 3
                                                             or pipeline.spine_cover(rd["reading"]) < WALL_SPINE_COVER):
            try:                   # few books, or "spines" covering little of the view: a page on a wall? (one model call)
                page = pipeline.paper_stage(d / "stages", d / "frames" / f"{frame_id}.jpg", frame_id, state["mode"],
                                            state.get("wall_paper_mm"), usage_log=d / "usage.jsonl")
                auto_wall = bool(page.get("H"))
            except Exception as e:
                store.event(state, "paper_stage_failed", frame_id=frame_id, error=f"{type(e).__name__}: {str(e)[:120]}")
        if state["mode"] != "fixture" and (auto_wall or wall_view):
            try:
                ref = page if auto_wall else measure.card_in_photo(d / "stages" / "scale", d / "frames", frame_id)
                if not ref and wall_view:
                    ref = pipeline.paper_stage(d / "stages", d / "frames" / f"{frame_id}.jpg", frame_id,
                                               state["mode"], state.get("wall_paper_mm"), usage_log=d / "usage.jsonl")
                if ref and ref.get("H") and ref.get("kind") in ("paper", "wall_marker"):
                    _, wall = pipeline.measure_surface(d / "frames" / f"{frame_id}.jpg", captured, "wall", ref,
                                                       measure.size_factor(ref, state.get("scale_square_mm"), None),
                                                       usage_log=d / "usage.jsonl")
                    if wall["ok"]:
                        wall_feedback = "Wall measured in this photo. Capture the adjacent wall as well."
                    else:
                        _, tall = pipeline.measure_surface(d / "frames" / f"{frame_id}.jpg", captured, "wall_height", ref,
                                                           measure.size_factor(ref, state.get("scale_square_mm"), None),
                                                           usage_log=d / "usage.jsonl")
                        wall_feedback = ("Wall width and height measured from the ceiling edge and floor." if tall.get("width_m") else
                                         "Wall height measured in this photo." if tall["ok"] else
                                         "Wall height unavailable. Show the page with the floor below it and the ceiling above it in one view.")
            except Exception:
                wall_feedback = "Wall check unavailable for this photo. Hold the whole wall in view for another still."
        if (not wall_view and not auto_wall and state["mode"] != "fixture" and len(rd["reading"]["spines"]) >= 2
                and not measure.card_in_photo(d / "stages" / "scale", d / "frames", frame_id)):
            try:                   # a plain bank-card-size card held against the books (one model call)
                card = pipeline.card_stage(d / "stages", d / "frames" / f"{frame_id}.jpg", frame_id, state["mode"],
                                           usage_log=d / "usage.jsonl")
                if card.get("H"):
                    store.event(state, "id_card_found", frame_id=frame_id)
            except Exception as e:
                store.event(state, "card_stage_failed", frame_id=frame_id, error=f"{type(e).__name__}: {str(e)[:120]}")
        try:
            its = items_job.result()
            if state.get("country") in items_pricing.CURRENCY and state["mode"] != "fixture":
                for it in its["items"]:          # warm the comparable-price cache while the walk continues
                    _price_pool.submit(items_pricing.price_range, it, state["country"])
            if any(i["category"] in ("portrait", "framed_art") for i in its["items"]):
                _guide(sweep_id, "art_question", "There is a framed picture or portrait on camera. Ask whether it is an "
                                                 "original or a print, and record their answer.")
        except Exception as e:     # items stay undetected for this photo; books are unaffected
            store.event(state, "items_failed", frame_id=frame_id, error=f"{type(e).__name__}: {str(e)[:120]}")
        _provider_log(d, [{"stage": "read", "frame_id": frame_id, **p} for p in rd["provenance"]] +
                         [{"stage": "catalogue", "frame_id": frame_id, "spine_index": i, "source": m.get("lookup_source"),
                           "retrieved_at": m.get("retrieved_at")} for i, m in cat["matches"].items() if m])
        error = None
    except Exception as e:  # keep the walk going; the frame is marked failed and queued for review
        error = f"{type(e).__name__}: {str(e)[:200]}"
    if not items_job.done():   # the reading failed early: still let item detection finish and be saved
        try:
            items_job.result()
        except Exception:
            pass
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        frame = next(f for f in state["frames"] if f["id"] == frame_id)
        if rd is not None and not error and auto_wall:
            frame.update(role="wall", wall_found="a page on the wall")      # room geometry only; its spines are not books
        if wall_feedback:
            frame["wall_feedback"] = wall_feedback
        frame.update(status="failed" if error else "done", error=error, read_s=round(time.monotonic() - t0, 2),
                     spines=len(rd["reading"]["spines"]) if rd else 0, notes=rd["reading"]["notes"] if rd else None,
                     reader_cache=[p.get("cache") for p in rd["provenance"]] if rd else None)
        rebuild(state)
        state["timings"].setdefault("stages", {}).setdefault("read_frames_s", []).append(frame["read_s"])
        store.event(state, "frame_read", frame_id=frame_id, spines=frame["spines"], error=error)
        store.save(state)
    if state["status"] == "capturing":
        if wall_feedback:
            _guide(sweep_id, "wall_capture", wall_feedback)
        for region in state.get("inventory", {}).get("regions", {}).values():
            if frame_id in region.get("card_photos", []) and (region.get("parallax_error") or 0) > measure.PARALLAX_MAX:
                _guide(sweep_id, "shelf_scale", "Shelf scale failed. Ask for a steady straight-on view with the card flush against the spines, then the same view with the card removed.")
            elif frame_id in region.get("card_photos", []) and region.get("withheld_books"):
                _guide(sweep_id, "remove_card", "The card hides the ends of some spines. Ask them to remove the card and hand and hold the same row until a clear photo is saved.")
    if error:
        covered = [f["id"] for f in state["frames"] if f.get("covered_by") == frame_id and f["status"] == "covered"]
        if covered:
            _promote(sweep_id, covered[-1], f"the photo covering it ({frame_id}) could not be read")
    _prewarm_prices(state)
    if rd:
        sp = rd["reading"]["spines"]
        if any(x["cut_off"] and x["box_2d"][1] < 15 for x in sp):
            _guide(sweep_id, "cut_left", "Some spines are cut off at the LEFT edge of the last photo. Ask them to pan a little to the left.")
        elif any(x["cut_off"] and x["box_2d"][3] > 985 for x in sp):
            _guide(sweep_id, "cut_right", "Some spines are cut off at the RIGHT edge of the last photo. Ask them to pan a little to the right.")
        if sp and sum(x["legibility"] == "illegible" for x in sp) / len(sp) > 0.5:
            _guide(sweep_id, "unreadable", "Most spines in the last photo were unreadable. Ask them to move closer or add light.")
    elif error:
        _guide(sweep_id, "read_failed", "The last photo could not be read. Ask them to hold that view steady for a moment.")


def _wait_frames(sweep_id: str, deadline: float) -> None:
    while time.monotonic() < deadline:
        if not any(f["status"] in ("queued", "reading") for f in store.load(sweep_id)["frames"]):
            return
        time.sleep(0.5)


def finalize(sweep_id: str) -> None:
    deadline = time.monotonic() + 240
    _wait_frames(sweep_id, deadline)
    _read_tail(sweep_id)
    _wait_frames(sweep_id, deadline)
    t_room = time.monotonic()
    try:
        st = store.load(sweep_id)
        room_result = pipeline.room_stage(store.sweep_dir(sweep_id) / "stages", st["frames"], st["mode"],
                                          square_mm=st.get("scale_square_mm"), turns=st.get("room_turns"),
                                          usage_log=store.sweep_dir(sweep_id) / "usage.jsonl",
                                          card_long_mm=st.get("scale_card_long_mm"), paper_mm=st.get("wall_paper_mm"))
    except Exception as e:      # room values are withheld, the packet is still built
        room_result = {"withheld": [f"room stage failed: {type(e).__name__}: {str(e)[:120]}"]}
    t_price = time.monotonic()
    valuations, second = None, None
    st = store.load(sweep_id)
    if st.get("country") in books_pricing.RETAILERS:
        try:
            offline = st["mode"] == "fixture"
            valuations = books_pricing.value_books(st["books"], st["country"], offline=offline)
        except Exception as e:      # prices stay empty and queued; the packet is still built
            valuations = {"error": f"{type(e).__name__}: {str(e)[:150]}", "by_book": {}}
    item_values = {}
    if st.get("country") in items_pricing.CURRENCY:
        for it in st.get("items", []):
            try:
                item_values[it["id"]] = items_pricing.price_range(it, st["country"], offline=st["mode"] == "fixture")
            except Exception as e:
                item_values[it["id"]] = {"status": "provider_failed", "replacement_cost": None, "reason": type(e).__name__}
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        state["room"] = room_result
        state["valuations"], state["second_country"] = valuations, second
        _prewarmed.pop(sweep_id, None)
        state["item_valuations"] = item_values
        state["timings"].setdefault("stages", {})["pricing_s"] = round(time.monotonic() - t_price, 2)
        state["timings"].setdefault("stages", {})["room_s"] = round(time.monotonic() - t_room, 2)
        t0 = time.monotonic()
        try:
            packet.write(state)
            state["status"] = "complete"
            state["packet"] = {"ready": True, "built_at": store.now_iso(), "zip": "packet.zip"}
        except Exception as e:
            state["status"] = "packet_failed"
            state["packet"] = {"ready": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        timings = state["timings"]
        timings.setdefault("stages", {})["packet_build_s"] = round(time.monotonic() - t0, 3)
        timings["finish_to_packet_s"] = round(time.monotonic() - timings["finish_requested_monotonic"], 2)
        if state["packet"]["ready"]:
            state["spoken_summary"] = packet.summary_text(packet.build(state))
        store.event(state, "packet", **state["packet"])
        store.save(state)
        if state["packet"]["ready"]:  # rebuild once so the packet records its own finish time and summary
            packet.write(state)
    bridge = live.active(sweep_id)
    if bridge:
        text = state.get("spoken_summary") or "The packet could not be built; a person will follow up."
        asyncio.run_coroutine_threadsafe(bridge.speak_and_end(
            "The claim packet is ready. Tell the policyholder this summary in plain words, using exactly these numbers "
            f"and no others, then say goodbye: {text}"), bridge.loop)


# ---------- API ----------
class StartBody(BaseModel):
    mode: str = "live"
    device: str | None = None
    access_code: str | None = None


@app.post("/api/sweeps")
def start_sweep(body: StartBody, response: Response, request: Request):
    if body.mode not in ("live", "fixture"):
        raise HTTPException(400, "mode must be 'live' or 'fixture'")
    if ACCESS_CODE and not secrets.compare_digest((body.access_code or "").strip(), ACCESS_CODE):
        raise HTTPException(403, "Wrong access code")
    state, token = store.new_sweep(body.mode, body.device or request.headers.get("user-agent"))
    store.event(state, "started", mode=body.mode)
    store.save(state)
    response.set_cookie(cookie_name(state["id"]), token, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https", max_age=12 * 3600)
    return {"sweep": public_state(state), "token": token,
            "greeting": "Hi. I'll help you record your home library for a claim. First, which country are you in, "
                        "so I can price items in your local currency?"}


class LocaleBody(BaseModel):
    country: str


@app.post("/api/sweeps/{sweep_id}/locale")
def set_locale(sweep_id: str, body: LocaleBody, request: Request):
    owned(sweep_id, request)
    r = apply_locale(sweep_id, body.country, via="button")
    if not r["ok"]:
        raise HTTPException(400, f"Unsupported country. Supported: {', '.join(r['supported'])}")
    _notify_agent(sweep_id, f"The policyholder confirmed the country with the on-screen control: {r['country']}, currency {r['currency']}.")
    return public_state(store.load(sweep_id))


def _add_frame(sweep_id: str, data: bytes, source: str, role_hint: str | None = None, wall_label: str | None = None) -> dict:
    if len(data) > MAX_FRAME_BYTES or not (data[:3] == b"\xff\xd8\xff"):
        raise HTTPException(400, "Frames must be JPEG images under 15 MB")
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        if state["status"] != "capturing":
            raise HTTPException(409, "This sweep is finished; start a new sweep to capture more")
        if not state.get("country"):
            raise HTTPException(409, "Confirm the country first")
        if sum(f["status"] in ("queued", "reading") for f in state["frames"]) >= MAX_PENDING_FRAMES:
            raise HTTPException(429, "Still reading earlier frames; try again in a moment")
        frame_id = f"fr-{len(state['frames']) + 1:04d}"
        (store.sweep_dir(sweep_id) / "frames" / f"{frame_id}.jpg").write_bytes(data)
        w, h = _image_size(data)
        frame = {"id": frame_id, "received_at": store.now_iso(), "received_epoch": time.time(),
                 "sha256": hashlib.sha256(data).hexdigest(),
                 "bytes": len(data), "width": w, "height": h, "source": source, "status": "queued"}
        if role_hint:
            frame["role_hint"] = role_hint
        if role_hint and wall_label:
            frame["wall_label"] = wall_label
        state["frames"].append(frame)
        for st in state.get("corrections", []):
            if st.get("awaiting_view"):
                st["awaiting_view"] = False
                if time.time() <= st.get("awaiting_until", 0):        # too late = possibly a different view: leave for review
                    st["view_frame_id"], st["view_basis"] = frame_id, "photo taken right after the statement"
        store.event(state, "frame_saved", frame_id=frame_id, source=source)
        store.save(state)
        pending = sum(f["status"] in ("queued", "reading") for f in state["frames"])
    _triage_pool.submit(triage, sweep_id, frame_id)
    if pending >= BACKLOG_GUIDE:
        _guide(sweep_id, "slow_down", "Photos are queuing up for reading. Ask them to slow down and hold each shelf "
                                      "still for two or three seconds before moving on; nothing is lost.")
    return {**frame, "pending": pending}


@app.post("/api/sweeps/{sweep_id}/frames")
async def upload_frame(sweep_id: str, request: Request, file: UploadFile, source: str = "upload", role: str | None = None,
                       wall: str | None = None):
    """role=wall&wall=1|2: the claimant tapped "Wall 1/2 photo" (room geometry and items only; its spines are not
    read). Several photos of the same wall number are second chances, measured once."""
    owned(sweep_id, request)
    return _add_frame(sweep_id, await file.read(MAX_FRAME_BYTES + 1), source if source in ("upload", "camera_still") else "upload",
                      role_hint=role if role in ("wall", "clean_row") else None,
                      wall_label=wall if role == "wall" and wall in ("1", "2", "3", "4") else None)


@app.post("/api/sweeps/{sweep_id}/frames/fixture")
def fixture_frame(sweep_id: str, request: Request):
    state = owned(sweep_id, request)
    if state["mode"] != "fixture":
        raise HTTPException(409, "Fixture frames are only allowed in a fixture sweep")
    return _add_frame(sweep_id, FIXTURE_IMAGE.read_bytes(), "fixture")


@app.get("/api/sweeps/{sweep_id}")
def get_state(sweep_id: str, request: Request):
    return public_state(owned(sweep_id, request))


class ScaleBody(BaseModel):
    square_mm: float | None = None
    card_long_mm: float | None = None
    paper_w_mm: float | None = None
    paper_h_mm: float | None = None


@app.post("/api/sweeps/{sweep_id}/scale")
def set_scale(sweep_id: str, body: ScaleBody, request: Request):
    """The claimant's ruler measurements of the scale reference: one printed card square (printers often rescale)
    and/or the long side of a plain bank-card-size card (standard 85.6 mm; some ID cards differ)."""
    owned(sweep_id, request)
    if body.square_mm is None and body.card_long_mm is None and body.paper_w_mm is None and body.paper_h_mm is None:
        raise HTTPException(400, "Give the printed card square, the plain card's long side or the wall page's size, in mm")
    if (body.paper_w_mm is None) != (body.paper_h_mm is None) or (
            body.paper_w_mm is not None and not (50 <= body.paper_w_mm <= 1000 and 50 <= body.paper_h_mm <= 1000)):
        raise HTTPException(400, "Give the wall page's width and height in mm (each 50-1000 mm)")
    if body.square_mm is not None and not 20.0 <= body.square_mm <= 40.0:
        raise HTTPException(400, "Measure one square of the printed card; expected about 30 mm (20-40 mm)")
    if body.card_long_mm is not None and not 70.0 <= body.card_long_mm <= 100.0:
        raise HTTPException(400, "Measure the plain card's long side; a bank-size card is about 85.6 mm (70-100 mm)")
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        if body.square_mm is not None:
            state["scale_square_mm"] = round(body.square_mm, 2)
        if body.card_long_mm is not None:
            state["scale_card_long_mm"] = round(body.card_long_mm, 2)
        if body.paper_w_mm is not None:
            state["wall_paper_mm"] = [round(body.paper_w_mm, 1), round(body.paper_h_mm, 1)]
        rebuild(state)
        store.event(state, "scale_card_measured", square_mm=state.get("scale_square_mm"),
                    card_long_mm=state.get("scale_card_long_mm"))
        store.save(state)
    return {"ok": True, "square_mm": state.get("scale_square_mm"), "card_long_mm": state.get("scale_card_long_mm"),
            "paper_mm": state.get("wall_paper_mm"),
            "regions": state["inventory"]["regions"]}


class CorrectionBody(BaseModel):
    kind: str
    said: str
    target_id: str | None = None
    target_hint: str | None = None


@app.post("/api/sweeps/{sweep_id}/corrections")
def add_correction(sweep_id: str, body: CorrectionBody, request: Request):
    """A claimant statement from the on-screen controls (the voice path uses the same function)."""
    state = owned(sweep_id, request)
    if body.target_id and body.target_id not in {b["id"] for b in state["books"]} | {i["id"] for i in state.get("items", [])}:
        raise HTTPException(404, "Unknown target id")
    r = record_statement(sweep_id, body.kind, body.said, body.target_hint or "", via="button", target_id=body.target_id)
    if not r["ok"]:
        raise HTTPException(400, r["error"])
    return r


@app.post("/api/sweeps/{sweep_id}/finish")
def finish(sweep_id: str, request: Request):
    """Idempotent: repeated Finish never starts a second packet build."""
    owned(sweep_id, request)
    with store.lock(sweep_id):
        state = store.load(sweep_id)
        if state["status"] == "capturing":
            state["status"] = "finishing"          # the call stays open: the agent reads the summary once the packet exists
            state["timings"]["finish_requested_monotonic"] = time.monotonic()
            state["timings"]["finish_requested_at"] = store.now_iso()
            store.event(state, "finish_requested")
            store.save(state)
            t = threading.Thread(target=finalize, args=(sweep_id,), daemon=True)
            _finishers[sweep_id] = t
            t.start()
        else:
            store.event(state, "finish_repeated", status=state["status"])
            store.save(state)
    return public_state(state)


@app.get("/api/sweeps/{sweep_id}/packet.zip")
def download_packet(sweep_id: str, request: Request):
    state = owned(sweep_id, request)
    path = store.sweep_dir(sweep_id) / "packet.zip"
    if not (state.get("packet") or {}).get("ready") or not path.exists():
        raise HTTPException(409, "Packet not ready yet")
    return FileResponse(path, media_type="application/zip", filename=f"{sweep_id}-claim-packet.zip")


@app.get("/api/sweeps/{sweep_id}/packet/{rel:path}")
def packet_file(sweep_id: str, rel: str, request: Request):
    owned(sweep_id, request)
    base = (store.sweep_dir(sweep_id) / "packet").resolve()
    target = (base / rel).resolve()
    if base not in target.parents or not target.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(target)


@app.websocket("/ws/live")
async def live_socket(ws: WebSocket):
    sweep_id, token = ws.query_params.get("sweep", ""), ws.query_params.get("token", "")
    origin, host = ws.headers.get("origin", ""), ws.headers.get("host", "")
    try:
        state = store.load(sweep_id)
    except KeyError:
        state = None
    same_origin = origin in (f"https://{host}", f"http://{host}")
    if not state or not store.owner_ok(state, token) or not same_origin:
        await ws.close(code=1008)
        return
    if state["mode"] != "live" or state["status"] != "capturing":
        await ws.close(code=1008, reason="not a live, open sweep")
        return
    old = live.ACTIVE.get(sweep_id)
    if old:                                   # the phone reconnected while the old socket was half-dead: replace it
        old.closed = True
        with contextlib.suppress(Exception):
            await old.ws.close(code=1000)
        for _ in range(100):                  # let the old call finish saving (up to 10 s), never cut it off
            if old.finished.is_set():
                break
            await asyncio.sleep(0.1)
    await ws.accept()
    state = store.load(sweep_id)
    # a saved Gemini resumption handle (arrives seconds into a call) or any transcript means this sweep already
    # had a call: resume, do not greet again (a drop 4 s into a call had no transcript yet, 2026-11-19)
    resumed = bool(state.get("live_handle") or state.get("transcript"))
    tools = {"set_locale": lambda a: apply_locale(sweep_id, a.get("country_code", ""), via="voice"),
             "get_inventory_summary": lambda a: inventory_summary(sweep_id),
             "record_claimant_statement": lambda a: record_statement(sweep_id, a.get("kind", ""), a.get("said", ""),
                                                                     a.get("target_hint", ""), via=a.get("via", "voice"),
                                                                     live_frame=a.get("live_frame"))}
    await live.LiveBridge(sweep_id, ws, tools, resume_handle=state.get("live_handle"), resumed=resumed).run()


@app.get("/api/health")
def health():
    return {"ok": True, "access_required": bool(ACCESS_CODE), "live_model": config.LIVE_MODEL, "vision_models": config.VISION_MODELS,
            "locales": LOCALES, "pricing_configured": sorted(PRICING_CONFIGURED)}


@app.get("/cert")
def certificate():
    """The server's own public certificate, so an iPhone can install and trust it if Safari's
    one-time warning bypass does not cover the live (wss) connection. Not secret."""
    path = config.ROOT / "certs" / "cert.pem"
    if not path.exists():
        raise HTTPException(404, "No certificate (not serving HTTPS)")
    return FileResponse(path, media_type="application/x-x509-ca-cert", filename="library-claim-agent.crt")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.exception_handler(HTTPException)
def http_error(request: Request, exc: HTTPException):
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
