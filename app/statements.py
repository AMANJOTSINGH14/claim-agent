"""Claimant statements ("skip that shelf, those are not mine", "that is a first edition", "it is a print").

A statement keeps the claimant's own words (`said`, taken from the transcript, never the model's
paraphrase) and is attached to a stable target:
  - a VIEW (the evidence photo on camera when it was said); for "exclude" it covers every book seen there
  - a BOOK (physical ID), for single-object claims: edition, signed, condition
  - an ITEM, for art (original vs print); items are inventoried in Step 6.2, until then the claim waits on the view
If a single-object claim fits more than one book, it is AMBIGUOUS: the agent must ask which one.
`apply()` is pure and is re-run whenever books are rebuilt, so statements survive replays and recapture.
"""
from __future__ import annotations

import difflib
import re

KINDS = {"exclude": "not the claimant's property (exclude from the claim)",
         "edition": "edition claim, e.g. first edition",
         "signed": "signed copy claim",
         "condition": "condition statement",
         "art_original": "artwork is an original",
         "art_print": "artwork is a print",
         "other": "other statement"}
SINGLE_BOOK = {"edition", "signed", "condition"}
ART = {"art_original", "art_print"}


def _norm(t: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (t or "").lower())).strip()


def _title_score(hint: str, book: dict) -> float:
    h = _norm(hint)
    if len(h) < 3:
        return 0.0
    best = 0.0
    for t in (book.get("title"), book["observed"].get("title_text"), book["observed"].get("visible_text")):
        t = _norm(t)
        if not t:
            continue
        if h in t or t in h:
            return 1.0
        best = max(best, difflib.SequenceMatcher(None, h, t).ratio())
    return best


def _label(b: dict) -> str:
    return b.get("title") or b["observed"].get("title_text") or b["observed"].get("visible_text") or b["id"]


def _in_view(book: dict, view: str | None) -> bool:
    return bool(view) and (book.get("frame_id") == view or view in (book.get("seen_in") or []))


def resolve(st: dict, books: list[dict], views_read: set[str], items: list[dict] | None = None) -> dict:
    """Where does this statement apply? Returns status attached | ambiguous | pending | unresolved."""
    kind, view, hint = st["kind"], st.get("view_frame_id"), st.get("target_hint") or ""
    if st.get("superseded_by"):
        return {"status": "superseded", "targets": [], "candidates": []}
    if st.get("target_id"):                                   # explicit ID (button / API)
        return {"status": "attached", "targets": [st["target_id"]], "candidates": []}
    if kind == "exclude":
        if not view:
            return {"status": "pending", "targets": [], "candidates": [], "why": "waiting for a photo of this view"}
        if view not in views_read:
            return {"status": "pending", "targets": [], "candidates": [], "why": "photo not read yet"}
        return {"status": "attached", "targets": [b["id"] for b in books if _in_view(b, view)], "candidates": []}
    if kind in SINGLE_BOOK:
        scored = sorted(((s, b) for b in books if (s := _title_score(hint, b)) >= 0.75), key=lambda x: -x[0])
        if scored and (len(scored) == 1 or scored[0][0] - scored[1][0] > 0.15):
            return {"status": "attached", "targets": [scored[0][1]["id"]], "candidates": []}
        pool = [b for _, b in scored] or [b for b in books if _in_view(b, view) and b["observed"].get("legibility") != "illegible"]
        if len(pool) == 1:
            return {"status": "attached", "targets": [pool[0]["id"]], "candidates": []}
        if not pool:
            return {"status": "pending" if view and view not in views_read else "unresolved",
                    "targets": [], "candidates": [], "why": "no matching book yet"}
        return {"status": "ambiguous", "targets": [], "candidates": [_label(b) for b in pool][:6]}
    if kind in ART:
        art = [i for i in (items or []) if i["category"] in ("portrait", "framed_art") and _in_view(i, view)]
        if len(art) == 1:
            return {"status": "attached", "targets": [art[0]["id"]], "candidates": []}
        if len(art) > 1:
            return {"status": "ambiguous", "targets": [], "candidates": [i["description"] for i in art][:6]}
        return {"status": "pending" if not view or view not in views_read else "unresolved", "targets": [],
                "candidates": [], "why": "no artwork detected in that view yet"}
    return {"status": "attached" if view else "pending", "targets": [f"view:{view}"] if view else [], "candidates": []}


def apply(books: list[dict], statements: list[dict], views_read: set[str], items: list[dict] | None = None) -> list[dict]:
    """Attach statements and their effects to books/items. Pure: returns the resolutions, mutates `books`/`items`."""
    by_id = {b["id"]: b for b in books} | {i["id"]: i for i in (items or [])}
    out = []
    for st in statements or []:
        r = resolve(st, books, views_read, items)
        out.append({"statement_id": st["id"], **r})
        if r["status"] != "attached":
            continue
        record = {k: st.get(k) for k in ("id", "at", "kind", "said", "via")}
        for tid in r["targets"]:
            b = by_id.get(tid)
            if not b:
                continue
            b.setdefault("claimant_statements", []).append(record)
            if st["kind"] == "exclude":
                b["excluded"] = {"reason": "claimant says not theirs", "statement_id": st["id"], "said": st.get("said")}
            elif st["kind"] in ART:
                b["art_status"] = "print" if st["kind"] == "art_print" else "original"
            elif st["kind"] in ("edition", "signed"):
                b["status"] = "needs_appraisal"
                b["review_reason"] = f"claimant statement ({st['kind']}): {st.get('said')!r}; route to human appraisal"
    return out
