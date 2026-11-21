"""Match a spine reading to a catalogue work (Open Library), keeping the reading separate.

The match never rewrites what the spine said. It proposes a work only when the visible title is
close to a catalogue title (and, if an author was read, the author agrees). Edition and ISBN are NOT
asserted here; a spine rarely distinguishes editions.
Responses are cached on disk by query, so replays and fixtures make no network calls.
"""
from __future__ import annotations

import difflib
import unicodedata
import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx

from . import config

USER_AGENT = "LibraryClaimAgent/0.1 (insurance inventory; catalogue lookup)"
CACHE = config.DATA_DIR / "cache" / "openlibrary"
FIXTURE_CACHE = config.ROOT / "tests" / "fixtures" / "catalogue"
MATCH_THRESHOLD = 0.86


def norm(text: str | None) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()   # García -> Garcia
    text = text.lower().replace(" / ", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _cache_path(base: Path, query: dict) -> Path:
    key = hashlib.sha256(json.dumps(query, sort_keys=True).encode()).hexdigest()[:20]
    return base / f"search_{key}.json"


def search(title: str, author: str | None = None, *, offline: bool = False, refresh: bool = False) -> dict:
    """Return {"docs": [...], "source": "network"|"cache"|"fixture"|"unavailable", ...}.
    `refresh` skips the disk cache and asks the network again (never in offline mode)."""
    query = {"title": norm(title), "author": norm(author) or None}
    for base, label in ((FIXTURE_CACHE, "fixture"), (CACHE, "cache")) if (offline or not refresh) else ():
        p = _cache_path(base, query)
        if p.exists():
            return {**json.loads(p.read_text(encoding="utf-8")), "source": label}
    if offline:
        return {"docs": [], "source": "unavailable", "reason": "offline: no recorded catalogue response"}
    params = {"title": query["title"], "fields": "key,title,author_name,first_publish_year,edition_count", "limit": 5}
    if query["author"]:
        params["author"] = query["author"]
    last_error = None
    for attempt in range(3):  # Open Library occasionally returns an empty body
        try:
            r = httpx.get("https://openlibrary.org/search.json", params=params,
                          headers={"User-Agent": USER_AGENT}, timeout=15)
            data = r.json()
            result = {"query": query, "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      "url": str(r.url), "docs": data.get("docs", [])[:5]}
            p = _cache_path(CACHE, query)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
            return {**result, "source": "network"}
        except (httpx.HTTPError, ValueError) as e:
            last_error = type(e).__name__
            time.sleep(1 + attempt)
    return {"docs": [], "source": "unavailable", "reason": f"Open Library failed: {last_error}"}


GB_URL = "https://www.googleapis.com/books/v1/volumes"
GB_CACHE = config.DATA_DIR / "cache" / "googlebooks"


def gb_search(q: str, *, offline: bool = False, refresh: bool = False) -> dict:
    """Google Books volume search (free; GOOGLE_BOOKS_API_KEY in .env gives the project its own daily quota, without it
    a shared anonymous quota is used, which can be used up). {"items": [...], "source": ..., "reason": ...}."""
    path = GB_CACHE / (hashlib.sha256(q.encode()).hexdigest()[:24] + ".json")
    if (offline or not refresh) and path.exists():
        return {**json.loads(path.read_text(encoding="utf-8")), "source": "cache"}
    if offline:
        return {"items": [], "source": "unavailable", "reason": "offline: no recorded Google Books response"}
    params = {"q": q, "printType": "books", "maxResults": 20, "langRestrict": "en"}
    if os.getenv("GOOGLE_BOOKS_API_KEY"):
        params["key"] = os.environ["GOOGLE_BOOKS_API_KEY"]
    try:
        r = httpx.get(GB_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=15)
        if r.status_code != 200:
            return {"items": [], "source": "unavailable", "reason": f"Google Books HTTP {r.status_code}"}
        result = {"query": q, "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "url": GB_URL + "?q=" + q,
                  "items": r.json().get("items") or []}
    except (httpx.HTTPError, ValueError) as e:
        return {"items": [], "source": "unavailable", "reason": f"Google Books failed: {type(e).__name__}"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return {**result, "source": "network"}


def gb_volumes(items: list[dict]) -> list[dict]:
    """Printed English books from a Google Books answer: title, subtitle, authors, publisher, year, ISBN-13."""
    out = []
    for it in items:
        v = it.get("volumeInfo") or {}
        isbns = [i["identifier"] for i in v.get("industryIdentifiers") or [] if i.get("type") == "ISBN_13"]
        if v.get("printType", "BOOK") != "BOOK" or (v.get("language") or "en") != "en":
            continue
        year = re.search(r"(\d{4})", v.get("publishedDate") or "")
        out.append({"id": it.get("id"), "title": v.get("title") or "", "subtitle": v.get("subtitle") or "",
                    "authors": v.get("authors") or [], "publisher": v.get("publisher") or "",
                    "year": int(year.group(1)) if year else 0, "isbn": isbns[0] if isbns else None})
    return out


def _title_score(read: str, vol: dict) -> float:
    """How well a spine reading matches a volume: its title, or title + subtitle (a spine may show the subtitle)."""
    r = norm(read)
    full = norm(vol["title"] + " " + vol["subtitle"])
    s = max(difflib.SequenceMatcher(None, r, norm(vol["title"])).ratio(), difflib.SequenceMatcher(None, r, full).ratio())
    return max(s, 0.9) if len(r) >= 12 and r in full else s


def google_match(title_text: str, author_text: str | None, publisher_text: str | None = None, *,
                 offline: bool = False, refresh: bool = False) -> dict:
    """Second catalogue, used when Open Library has no confident match. Accepted only when exactly ONE distinct work
    (title + first author) matches the spine's words; for a one-word title, the spine's publisher must match too.
    Otherwise matched=False with the reason (e.g. several books share the title): never a guess."""
    words = norm(title_text).split()
    q = "intitle:" + " ".join(words[:6]) + (" inauthor:" + norm(author_text).split()[-1] if author_text and norm(author_text) else "")
    res = gb_search(q, offline=offline, refresh=refresh)
    out = {"matched": False, "catalogue": "googlebooks", "lookup_source": res.get("source"), "lookup_url": res.get("url"),
           "retrieved_at": res.get("retrieved_at"), "query": q}
    if res.get("source") == "unavailable":
        return {**out, "score": 0.0, "reason": res.get("reason")}
    works = {}
    for vol in gb_volumes(res.get("items") or []):
        score = _title_score(title_text, vol)
        if score < MATCH_THRESHOLD:
            continue
        if author_text and vol["authors"] and not author_agrees(author_text, vol["authors"]):
            continue
        if len(words) <= 1 and not (publisher_text and set(norm(publisher_text).split()) & set(norm(vol["publisher"]).split())):
            continue                                   # one word ("MARK") needs the publisher printed on the spine too
        key = (norm(vol["title"]), norm(vol["subtitle"]), norm((vol["authors"] or [""])[0]))
        works.setdefault(key, []).append({**vol, "score": round(score, 3)})
    if len(works) != 1:
        return {**out, "score": 0.0, "reason": "no Google Books volume matches the spine" if not works else
                f"{len(works)} different books match the spine's words: not identified"}
    vols = next(iter(works.values()))
    best = max(vols, key=lambda v: v["score"])
    return {**out, "matched": True, "score": best["score"], "work_key": "gb:" + (best["id"] or ""),
            "title": best["title"] + (": " + best["subtitle"] if best["subtitle"] else ""), "authors": best["authors"],
            "first_publish_year": min((v["year"] for v in vols if v["year"]), default=None),
            "gb_isbns": [v["isbn"] for v in sorted(vols, key=lambda v: -v["year"]) if v["isbn"]]}


def author_agrees(author_text: str, names: list[str]) -> bool:
    """Word-level, accent-insensitive: a surname alone on the spine ("TOLKIEN") agrees with "J. R. R. Tolkien"."""
    seen = {w for w in norm(author_text).split() if len(w) > 2}
    for n in names:
        for w in norm(n).split():
            if len(w) > 2 and any(difflib.SequenceMatcher(None, w, x).ratio() >= 0.85 for x in seen):
                return True
    return False


def query_variants(title_text: str) -> list[str]:
    """Spines often print series name and volume number around the title ("THE FAMOUS FIVE / 10 / Five On a /
    Secret Trail"). Try the full reading, then without number-only lines and without the first (series) line,
    Every variant is made only of words the spine shows; nothing is added."""
    parts = [p.strip() for p in title_text.split(" / ") if p.strip()]
    no_num = [p for p in parts if not re.fullmatch(r"[\d.#]+", p)]
    # (no "longest line" variant: on series spines that is the series name, e.g. "THE FAMOUS FIVE", and
    #  matching it would assert a specific book the spine does not name)
    out = [title_text, " ".join(no_num), " ".join(no_num[1:]) if len(no_num) > 2 else ""]
    seen, uniq = set(), []
    for q in out:
        if q and len(norm(q)) >= 3 and norm(q) not in seen:
            seen.add(norm(q)); uniq.append(q)
    return uniq


def match(title_text: str | None, author_text: str | None, *, offline: bool = False, refresh: bool = False,
          publisher_text: str | None = None) -> dict | None:
    """Best catalogue work for a reading (Open Library, then Google Books), or a dict with matched=False and the reason."""
    if not title_text or "…" in title_text or len(norm(title_text)) < 3:
        return {"matched": False, "reason": "title not fully legible"}
    best_out = None
    for q in query_variants(title_text):
        out = _match_one(q, author_text, offline=offline, refresh=refresh)
        out["query"] = q
        if out["matched"]:
            return out
        if best_out is None or (out.get("score") or 0) > (best_out.get("score") or 0):
            best_out = out
    sub = subtitle_match(title_text, author_text, offline=offline, refresh=refresh)
    if sub and sub["matched"]:
        return sub
    gm = google_match(title_text, author_text, publisher_text, offline=offline, refresh=refresh)
    if gm["matched"]:
        return {**gm, "openlibrary_best": {k: best_out.get(k) for k in ("title", "score")} if best_out else None}
    if best_out is not None:
        best_out["google_books"] = gm.get("reason")
    return best_out


SUBTITLE_CACHE = config.DATA_DIR / "cache" / "openlibrary_subtitle"


def _content_words(text: str | None) -> set[str]:
    return set(norm(text).split())


def subtitle_match(title_text: str, author_text: str | None, *, offline: bool = False, refresh: bool = False) -> dict | None:
    """A spine printing a short title on its own line among its subtitle lines ("REIMAGINING THE WAY / YOU RELATE TO
    GOD / with", books-only practice run 2026-11-20): the full reading is not a catalogue title, and the short line
    alone is too common to match. Accepted only when an author was read, one line is exactly a catalogue title by an
    agreeing author, the other lines are exactly that work's subtitle (the same words), and only one work qualifies.
    Every word comes from the spine; a series name with a volume title under it does not pass (its other lines are
    not the series work's subtitle)."""
    lines = [p.strip() for p in (title_text or "").split(" / ") if p.strip()]
    if not author_text or not norm(author_text) or len(lines) < 2:
        return None
    for i, line in enumerate(lines):
        rest = _content_words(" ".join(lines[:i] + lines[i + 1:]))
        if len(norm(line)) < 3 or not rest:
            continue
        query = {"title": norm(line), "author": norm(author_text), "fields": "subtitle"}
        p = _cache_path(SUBTITLE_CACHE, query)
        if p.exists() and not refresh:
            res = {**json.loads(p.read_text(encoding="utf-8")), "source": "cache"}
        elif offline:
            continue
        else:
            try:
                r = httpx.get("https://openlibrary.org/search.json", headers={"User-Agent": USER_AGENT}, timeout=15,
                              params={"title": query["title"], "author": query["author"], "limit": 10,
                                      "fields": "key,title,subtitle,author_name,first_publish_year,edition_count"})
                res = {"query": query, "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "url": str(r.url),
                       "docs": r.json().get("docs", [])[:10]}
            except (httpx.HTTPError, ValueError):
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
            res = {**res, "source": "network"}
        hits = {d["key"]: d for d in res.get("docs", []) if d.get("key") and d.get("subtitle")
                and norm(d.get("title")) == norm(line) and author_agrees(author_text, d.get("author_name") or [])
                and _content_words(d["subtitle"]) == rest}
        if len(hits) == 1:
            d = next(iter(hits.values()))
            return {"matched": True, "score": 1.0, "catalogue": "openlibrary", "lookup_source": res["source"],
                    "lookup_url": res.get("url"), "retrieved_at": res.get("retrieved_at"), "reason": None,
                    "work_key": d["key"], "title": d["title"], "authors": d.get("author_name"),
                    "first_publish_year": d.get("first_publish_year"), "query": line,
                    "basis": "one spine line is the catalogue title; the other lines are exactly its subtitle; author agrees"}
    return None


def _match_one(title_text: str, author_text: str | None, *, offline: bool, refresh: bool) -> dict:
    res = search(title_text, author_text, offline=offline, refresh=refresh)
    best, best_score = None, 0.0
    for doc in res.get("docs", []):
        score = difflib.SequenceMatcher(None, norm(title_text), norm(doc.get("title"))).ratio()
        if author_text and doc.get("author_name") and not author_agrees(author_text, doc["author_name"]):
            score *= 0.8
        if score > best_score:
            best, best_score = doc, score
    out = {"matched": bool(best and best_score >= MATCH_THRESHOLD), "score": round(best_score, 3),
           "catalogue": "openlibrary", "lookup_source": res.get("source"), "lookup_url": res.get("url"),
           "retrieved_at": res.get("retrieved_at"), "reason": res.get("reason")}
    if best:
        out.update(work_key=best.get("key"), title=best.get("title"), authors=best.get("author_name"),
                   first_publish_year=best.get("first_publish_year"))
    return out
