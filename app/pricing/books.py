"""Book valuation (Step 6.1): sourced, dated, verified offers only.

Replacement cost = the lowest VERIFIED new offer for a currently sold equivalent copy in the claimant's market:
editions of the identified work (Open Library, English, with ISBN, newest first) are tried at retailers whose
product pages state the price in structured data. An offer is verified only if the page shows the same ISBN,
the market's currency, "new" condition and a positive amount; bundles / box sets are rejected. Every comparable
looked at is kept. With no local offer, a sourced foreign offer is converted at the dated ECB rate (flagged).
Used value needs a used-price source; none is authorised -> null, queued.
Appraisal: claimant edition/signed statement, visible edition cue, first published before 1900, or replacement
above APPRAISAL_THRESHOLD in the local currency -> needs_appraisal, excluded from totals.
"""
from __future__ import annotations

import difflib
import hashlib
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation

import httpx

from .. import cache, store
from . import fx, web

VERSION = "book-offer-v4"
APPRAISAL_THRESHOLD = Decimal("250")         # in the claimant's local currency (documented in the packet)
CURRENCY = {"US": "USD", "GB": "GBP"}
STORES = {
    "Barnes & Noble": "https://www.barnesandnoble.com/w/?ean={isbn}",
    "Bookshop.org": "https://bookshop.org/book/{isbn}",
    "Bookshop.org UK": "https://uk.bookshop.org/book/{isbn}",
}
# One store per market (operator's decision, 2026-11-20): one source makes every price comparable with the next and
# with the hand-checked list. Barnes & Noble's prices for the claimant's own eight editions equalled the publishers'
# list prices for 7 of 8 books, and it never refused a request (56 pages read, 0 blocked).
RETAILERS = {
    "US": [("Barnes & Noble", STORES["Barnes & Noble"])],
    "GB": [("Bookshop.org UK", STORES["Bookshop.org UK"])],
}
BUNDLE_WORDS = re.compile(r"\b(box(ed)? set|bundle|collection|set of|\d+[- ]book|books? \d+ ?- ?\d+|omnibus)\b", re.I)
GRAPHIC_EDITION = re.compile(r"\bgraphic (?:novel|adaptation)\b", re.I)
LARGE_PRINT = re.compile(r"\b(?:large|giant|big)[- ]?(?:print|type)\b", re.I)
BIBLE_TRANSLATION = re.compile(r"\b(NIV|NLT|NKJV|KJV|ESV|NASB|CSB|HCSB|NRSV|RSV|AMP|MSG|NET|CEB|NCV|NIRV|TLB)\b", re.I)


def translations(text: str | None) -> set[str]:
    """Bible translation codes in a text ("NIV / STUDY BIBLE" -> {"NIV"})."""
    return {m.upper() for m in BIBLE_TRANSLATION.findall(text or "")}


def _special_edition(texts, graphic: bool, large_print: bool, translation=frozenset(), indexed=False) -> str | None:
    """Why an edition is not the claimant's: a graphic adaptation or a large-print edition that the spine does not
    show (practice runs 4-7 priced a Bible at a large-print edition its spine did not show; failure log 22)."""
    if not graphic and any(GRAPHIC_EDITION.search(t or "") for t in texts):
        return "graphic edition unsupported by spine evidence"
    if not large_print and any(LARGE_PRINT.search(t or "") for t in texts):
        return "large-print edition unsupported by spine evidence"
    if not indexed and any(re.search(r"(?<!non-)\bindexed\b", t or "", re.I) for t in texts):
        return "indexed edition unsupported by spine evidence"
    if translation:                      # the spine names a Bible translation: an edition naming another one is not it
        other = set().union(*(translations(t) for t in texts)) - set(translation)
        if other:
            return f"different Bible translation ({', '.join(sorted(other))}) from the spine ({', '.join(sorted(translation))})"
    return None
MAX_EDITIONS = 6
# Binding seen on the spine selects among equivalent editions (operator's decision, 2026-11-20). BINDING_MATCH=0 turns it off.
BINDING_MATCH = os.getenv("BINDING_MATCH", "1") != "0"
BINDINGS = ("leather_like", "hardcover", "paperback")
LEATHER = re.compile(r"leather|leathersoft|leatherlike|leathertouch|imitation leather|bonded leather|flexisoft|tutone", re.I)


def binding_class(offer: dict) -> str | None:
    """Binding type of a listing from its name and format: leather_like, hardcover, paperback, or None."""
    name, fmt = offer.get("name") or "", offer.get("format") or ""
    if LEATHER.search(name):
        return "leather_like"
    if re.search(r"paperback|softcover|trade paper", f"{fmt} {name}", re.I):
        return "paperback"
    if re.search(r"hardcover|hardback", f"{fmt} {name}", re.I):
        return "hardcover"
    return None
SECOND_COUNTRY_BOOKS = 10
# Print-on-demand / self-published reprints dominate "newest editions" of popular older titles (found on the
# fixture: Lulu, "Independently Published", Amazon KDP 979-8 ISBNs). They are not what a bookshop sells as a
# replacement copy, so they are skipped, as are e-book/audio formats.
SELF_PUBLISHED = re.compile(r"independently published|lulu|createspace|kindle direct|kdp|amazon digital|blurb|bookbaby", re.I)
NOT_PRINT = re.compile(r"e-?book|electronic|audio|kindle|digital|mp3|cd", re.I)
EDITION_CUES = re.compile(r"first edition|1st edition|signed|limited edition|numbered", re.I)


def editions(work_key: str, *, offline: bool = False) -> list[dict]:
    """English editions with an ISBN-13, newest first (cached)."""
    sha = hashlib.sha256(work_key.encode()).hexdigest()
    hit = cache.get("ol_editions", "openlibrary", "v2", sha)
    if hit:
        return hit["response"]
    if offline:
        return []
    out = []
    try:
        r = httpx.get(f"https://openlibrary.org{work_key}/editions.json", params={"limit": 60},
                      headers={"User-Agent": web.USER_AGENT}, timeout=20)
        for e in r.json().get("entries", []):
            langs = [l.get("key") for l in e.get("languages", [])]
            if langs and "/languages/eng" not in langs:
                continue
            pubs = " ".join(e.get("publishers") or [])
            if SELF_PUBLISHED.search(pubs) or NOT_PRINT.search(e.get("physical_format") or ""):
                continue
            for isbn in e.get("isbn_13", []):
                if isbn.startswith("9798"):
                    continue
                year = re.search(r"(\d{4})", e.get("publish_date", "") or "")
                out.append({"isbn": isbn, "year": int(year.group(1)) if year else 0, "format": e.get("physical_format"),
                            "publishers": e.get("publishers"), "title": e.get("title")})
    except (httpx.HTTPError, ValueError):
        return []
    out.sort(key=lambda e: -e["year"])
    cache.put("ol_editions", "openlibrary", "v2", sha, out, created_at=store.now_iso(), meta={"work": work_key})
    return out


def check_offer(page: web.PageResult, isbn: str, market: str, title: str | None) -> list[dict]:
    """Each structured offer on a page, with the reasons it was accepted or rejected."""
    out = []
    identified_offers = any(o.isbn or o.gtin or o.sku for o in page.offers)
    def identifiers(offer):
        return {re.sub(r"[\s-]", "", value) for value in (offer.isbn, offer.gtin, offer.sku) if value}
    def edition_name(name):
        return re.sub(r"\s*\((?:leatherlike|leather|hardcover|paperback|hardback|softcover)\b[^()]*\)$", "",
                      name, flags=re.I).strip().casefold()
    group_names = {(o.variant_group, edition_name(o.name)) for o in page.offers
                   if o.variant_group is not None and o.name and isbn in identifiers(o)}
    for o in page.offers:
        ids = identifiers(o)
        reasons = []
        try:
            amount = Decimal(str(o.price)) if o.price is not None else None
        except InvalidOperation:
            amount = None
        if not (isbn in ids or ("0" + isbn) in ids or (not identified_offers and page.expected_id_on_page)):
            reasons.append("different edition/ISBN")
        if NOT_PRINT.search(o.book_format or "") or re.search(r"\((?:e[- ]?book|audiobook|NOOK Book)\)", o.name or "", re.I):
            reasons.append("digital or audio edition of a physical book")
        if o.currency != CURRENCY[market]:
            reasons.append(f"wrong market currency ({o.currency})")
        if amount is None or amount <= 0:
            reasons.append("no positive amount")
        cond = (o.condition or "").lower()
        if cond and "new" not in cond:
            reasons.append(f"not new ({o.condition})")
        name = o.name or page.title or ""
        if BUNDLE_WORDS.search(name) and not (title and BUNDLE_WORDS.search(title)):
            reasons.append("bundle / box set")
        out.append({"amount": str(amount) if amount is not None else None, "currency": o.currency, "condition": o.condition,
                    "availability": o.availability, "name": name[:120], "format": o.book_format,
                    "verified": not reasons, "rejected_because": reasons})
        # A retailer can explicitly group the print and digital products. Retain
        # a different print ISBN as a lead for a separate ISBN-verified lookup.
        base = edition_name(name)
        if ((o.variant_group, base) in group_names and re.fullmatch(r"Hardcover|Hardback|Paperback|Softcover", o.book_format or "", re.I)
                and reasons == ["different edition/ISBN"] and not re.search(r"\b(indexed|collector|signed|limited|bundle|boxed)\b", name, re.I)):
            alt = next((v for v in sorted(ids) if re.fullmatch(r"97[89]\d{10}", v)), None)
            if alt:
                out[-1]["related_print_isbn"] = alt
    return out


def fetch_offers(retailer: str, url: str, isbn: str, market: str, title: str | None, *, refresh=False, offline=False) -> dict:
    sha = hashlib.sha256(url.encode()).hexdigest()
    hit = None if refresh else cache.get("offer", retailer, VERSION, sha, extra={"market": market})
    if not hit and not refresh:
        old = cache.get("offer", retailer, "book-offer-v1", sha, extra={"market": market})
        if old:
            records = old["response"].get("offers", [])
            # Earlier parsers missed format-labelled variants. Reuse positively
            # identified print offers, and preserve offline evidence of misses.
            verified = [o.get("format") or "" for o in records if o.get("verified")]
            print_only = verified and all(re.search(r"hardcover|hardback|paperback|softcover|mass market|leather|board book",
                                                    fmt, re.I) and not NOT_PRINT.search(fmt) for fmt in verified)
            if print_only or (offline and not records):
                hit = old
    if hit:
        return {**hit["response"], "cache": "hit"}
    if offline:
        return {"retailer": retailer, "url": url, "isbn": isbn, "status": "not_fetched_offline", "offers": [], "cache": "miss"}
    page = web.fetch(url, expect_id=isbn)
    if page.error and ("robots" in page.error or "HTTP 403" in page.error or "HTTP 429" in page.error):
        status = "blocked"
    elif page.error and page.error.startswith("HTTP 404"):
        status = "no_offer"
    elif page.error:
        status = "error"
    else:
        status = "fetched"
    rec = {"retailer": retailer, "url": url, "final_url": page.final_url, "isbn": isbn, "market": market,
           "retrieved_at": page.retrieved_at, "status": status, "http": page.status, "error": page.error,
           "offers": check_offer(page, isbn, market, title) if status == "fetched" else []}
    if status == "fetched" and not any(o["verified"] for o in rec["offers"]):
        rec["status"] = "no_matching_offer"
    cache.put("offer", retailer, VERSION, sha, rec, extra={"market": market}, created_at=store.now_iso())
    time.sleep(0.8)                                      # polite: low volume per retailer
    return {**rec, "cache": "fresh"}


GENERIC_IMPRINT = {"books", "book", "press", "publishing", "publishers", "publisher", "inc", "ltd", "llc", "group",
                   "house", "the", "and", "nonfiction", "fiction", "edition", "classics", "media", "company"}


def _imprint_words(text: str | None) -> set[str]:
    """A publisher's distinctive words; spine lines, case and generic words like "Books" or "Press" ignored."""
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 2 and w not in GENERIC_IMPRINT}


def google_editions(title: str | None, author: str | None, *, offline: bool = False, known=(), publisher=None) -> list[dict]:
    """Current editions from Google Books (free) for a work Open Library knows only in older editions: volumes whose
    title matches and whose author agrees (and the spine's publisher, if one was read), newest first. Refused when
    neither an author nor a publisher narrows it down, or when the matches come from several publishers: a generic
    title such as "Holy Bible" has hundreds of editions and picking one would be a guess. `known`: ISBNs already
    found by the catalogue match."""
    from .. import catalogue
    eds = [{"isbn": i, "year": 0, "format": None, "publishers": [], "title": title, "source": "googlebooks"} for i in known]
    if not title or not (author or publisher):
        return eds
    main = re.split(r"[:(]", title)[0]
    q = "intitle:" + catalogue.norm(main) + (" inauthor:" + catalogue.norm(author).split()[-1] if author and catalogue.norm(author) else "")
    for v in catalogue.gb_volumes(catalogue.gb_search(q, offline=offline).get("items") or []):
        if not v["isbn"] or v["isbn"].startswith("9798") or SELF_PUBLISHED.search(v["publisher"]):
            continue
        if difflib.SequenceMatcher(None, catalogue.norm(main), catalogue.norm(v["title"])).ratio() < catalogue.MATCH_THRESHOLD:
            continue
        if author and v["authors"] and not catalogue.author_agrees(author, v["authors"]):
            continue
        if publisher and not _imprint_words(publisher) & _imprint_words(v["publisher"]):
            continue
        eds.append({"isbn": v["isbn"], "year": v["year"], "format": None, "publishers": [v["publisher"]],
                    "title": v["title"], "source": "googlebooks"})
    found = [e for e in eds if e["publishers"]]
    if len({frozenset(_imprint_words(e["publishers"][0])) for e in found}) > 1:
        eds = [e for e in eds if not e["publishers"]]          # several publishers: no basis to choose an edition
    return sorted(eds, key=lambda e: -e["year"])


MAX_SIBLINGS = 8


def sibling_editions(work_key: str, title: str | None, author: str | None, *, publisher=None,
                     offline: bool = False) -> list[dict]:
    """Editions of the same book filed under other Open Library work records, newest first.

    Open Library often splits one book into several work records (practice run 7: ten records for one title, the
    matched one holding only a 2001 hardcover no shop sells, the current editions on others). A record counts when its
    main title equals the matched title and its author agrees, and only editions from the publisher read on the spine
    count. Without an author or a publisher on the spine there is no basis: a title like "Holy Bible" has hundreds of
    records."""
    from .. import catalogue
    if not title or not author or not publisher or not _imprint_words(publisher):
        return []
    main = catalogue.norm(re.split(r"[:(]", title)[0])
    if not main:
        return []
    sha = hashlib.sha256(f"{main}|{catalogue.norm(author)}".encode()).hexdigest()
    hit = cache.get("ol_siblings", "openlibrary", "v1", sha)
    if hit:
        keys = hit["response"]
    elif offline:
        return []
    else:
        try:
            r = httpx.get("https://openlibrary.org/search.json",
                          params={"title": main, "author": catalogue.norm(author), "fields": "key,title,author_name", "limit": 20},
                          headers={"User-Agent": web.USER_AGENT}, timeout=20)
            docs = r.json().get("docs", [])
        except (httpx.HTTPError, ValueError):
            return []
        keys = [d["key"] for d in docs if d.get("key") and d.get("author_name")
                and catalogue.norm(re.split(r"[:(]", d.get("title") or "")[0]) == main
                and catalogue.author_agrees(author, d["author_name"])]
        cache.put("ol_siblings", "openlibrary", "v1", sha, keys, created_at=store.now_iso(),
                  meta={"title": main, "author": catalogue.norm(author)})
    out = []
    for key in [k for k in keys if k != work_key][:MAX_SIBLINGS]:
        out.extend({**e, "source": "openlibrary-duplicate", "work": key} for e in editions(key, offline=offline))
    words = _imprint_words(publisher)
    out = [e for e in out if any(words & _imprint_words(p) for p in e.get("publishers") or [])]
    return sorted(out, key=lambda e: -e["year"])


def translation_editions(title, translation, *, publisher=None, offline=False):
    """A translation printed on the spine can identify an equivalent text across catalogue works. Only with the
    publisher read on the spine, and only that publisher's editions: "Holy Bible" + NKJV alone matches hundreds of
    different Bibles, and practice runs priced a compact leather-soft Bible at a 5.99-7.20 paperback outreach edition."""
    from .. import catalogue
    if not title or len(translation) != 1 or not publisher or not _imprint_words(publisher):
        return []
    code = next(iter(translation))
    query = f"{title} {code}"
    words = set(catalogue.norm(query).split()) - {"the"}
    sha = hashlib.sha256(query.casefold().encode()).hexdigest()
    hit = cache.get("ol_translations", "openlibrary", "v1", sha)
    if hit:
        keys = hit["response"]
    elif offline:
        return []
    else:
        try:
            response = httpx.get("https://openlibrary.org/search.json", params={"title": query, "fields": "key,title", "limit": 24},
                                 headers={"User-Agent": web.USER_AGENT}, timeout=10)
            response.raise_for_status()
            keys = [r["key"] for r in response.json().get("docs", []) if r.get("key", "").startswith("/works/")
                    and set(catalogue.norm(r.get("title", "")).split()) - {"the"} == words]
        except (httpx.HTTPError, ValueError):
            return []
        cache.put("ol_translations", "openlibrary", "v1", sha, keys, created_at=store.now_iso())
    found = [ed for key in keys[:MAX_SIBLINGS] for ed in editions(key, offline=offline)
             if translations(ed.get("title")) == set(translation)
             and any(_imprint_words(publisher) & _imprint_words(p) for p in ed.get("publishers") or [])]
    return sorted(found, key=lambda ed: -ed["year"])


def price_work(work_key: str, title: str | None, market: str, *, publisher=None, graphic=False, large_print=False,
               translation=frozenset(), indexed=False, binding=None,
               rejected_isbns=(), refresh=False, offline=False, author=None, known_isbns=()) -> dict:
    """Lowest verified new offer in `market` among the newest English editions of the work on sale (all editions of the
    newest publication year with an offer). Sources in order, each only when the one before found no offer: the
    matched Open Library work's editions, the same book's other Open Library records (spine publisher required),
    then current editions from Google Books."""
    eds = [] if work_key.startswith("gb:") else editions(work_key, offline=offline)
    spine_words = _imprint_words(publisher) if publisher else set()
    retailers = RETAILERS.get(market, [])

    def offers_for(retailer, pattern, ed):
        return fetch_offers(retailer, pattern.format(isbn=ed["isbn"]), ed["isbn"], market, title, refresh=refresh, offline=offline)

    def group(e):
        """Editions tried together: the spine's publisher first ("BANTAM / BOOKS / NONFICTION" on a spine is the
        catalogue's "Bantam Books"), then newest first. Once one has an offer, the rest of its group is compared too."""
        return (not any(spine_words & _imprint_words(p) for p in e.get("publishers") or []), -e["year"])
    eds = sorted(eds, key=lambda e: group(e)[0])
    # Catalogue duplicates can otherwise consume multiple slots in the six-edition budget.
    seen = set(rejected_isbns)
    candidates = []
    for ed in eds:
        if ed["isbn"] not in seen:
            candidates.append(ed)
            seen.add(ed["isbn"])
    rejected = set(rejected_isbns)
    looked, best, best_group = [], None, None
    tried = 0
    skipped = 0                       # editions rejected as another format do not use up the budget
    for ed in candidates[:2 * MAX_EDITIONS]:
        if tried - skipped >= MAX_EDITIONS or (best and group(ed) != best_group):
            break
        tried += 1
        edition_records = []
        for retailer, pattern in retailers:
            rec = offers_for(retailer, pattern, ed)
            edition_records.append(rec)
        names = [ed.get("title") or ""] + [o.get("name") or "" for rec in edition_records
                                           for o in rec["offers"] if o["verified"]] + \
                [rec.get("final_url") or rec.get("url") or "" for rec in edition_records if rec["offers"]]
        special = _special_edition(names, graphic, large_print, translation, indexed)
        if special:
            rejected.add(ed["isbn"])
            skipped += 1
        for rec in edition_records:
            if ed["isbn"] in rejected:
                reason = special or "edition rejected in the other market"
                rec = {**rec, "offers": [{**o, "verified": False, "rejected_because": [*o["rejected_because"], reason]}
                                          for o in rec["offers"]]}
            looked.append({k: rec.get(k) for k in ("retailer", "url", "isbn", "status", "retrieved_at", "http", "offers", "cache")}
                          | {"edition_year": ed["year"], "edition_format": ed["format"]})
            for o in rec["offers"]:
                if o["verified"] and (best is None or Decimal(o["amount"]) < Decimal(best["amount"])):
                    best = {**o, "retailer": rec["retailer"], "url": o.get("url") or rec.get("final_url") or rec["url"], "isbn": ed["isbn"],
                            "retrieved_at": rec["retrieved_at"], "edition_year": ed["year"]}
                    best_group = group(ed)
        # Editions in the same group as the best so far are compared too: the spine rarely shows the binding, so the
        # rule is the lowest new price among the newest editions on sale, not whichever binding is listed first.
    fallbacks = (("openlibrary-duplicate", lambda: sibling_editions(work_key, title, author, publisher=publisher, offline=offline)),
                 ("googlebooks", lambda: google_editions(title, author, offline=offline, known=known_isbns, publisher=publisher)),
                 ("openlibrary-translation", lambda: translation_editions(title, translation, publisher=publisher, offline=offline)))
    for source, find in fallbacks:
        if best or any(l.get("status") in ("blocked", "error") for l in looked):
            break
        more = [e for e in find() if e["isbn"] not in seen]
        for ed in more[:MAX_EDITIONS]:
            if ed["isbn"] in seen:
                continue
            if best and group(ed) != best_group:
                break
            seen.add(ed["isbn"])
            tried += 1
            for retailer, pattern in retailers:
                rec = offers_for(retailer, pattern, ed)
                special = _special_edition([ed.get("title") or ""] + [o.get("name") or "" for o in rec["offers"] if o["verified"]] + [rec.get("final_url") or rec.get("url") or ""],
                                           graphic, large_print, translation, indexed) if rec["offers"] else None
                if special:
                    rec = {**rec, "offers": [{**o, "verified": False, "rejected_because": [*o["rejected_because"], special]}
                                              for o in rec["offers"]]}
                looked.append({k: rec.get(k) for k in ("retailer", "url", "isbn", "status", "retrieved_at", "http", "offers", "cache")}
                              | {"edition_year": ed["year"], "edition_format": ed["format"], "edition_source": source})
                for o in rec["offers"]:
                    if o["verified"] and (best is None or Decimal(o["amount"]) < Decimal(best["amount"])):
                        best = {**o, "retailer": rec["retailer"], "url": o.get("url") or rec.get("final_url") or rec["url"], "isbn": ed["isbn"],
                                "retrieved_at": rec["retrieved_at"], "edition_year": ed["year"]}
                        best_group = group(ed)
    # Only a leather-like binding selects the edition: it is plain on a spine (texture, stitching). Hardcover vs
    # paperback is not (practice run 2026-11-20: a paperback read as "hardcover" was priced 27.99 for 18.99).
    wanted = binding if BINDING_MATCH and binding == "leather_like" else None
    binding_refusal = None

    def other_binding(offer):
        found = binding_class(offer)
        return found is not None and found != wanted
    if best is None or (wanted and other_binding(best)):
        # no offer yet, or the offer found has another binding than the spine shows: follow the retailer's links to the
        # same work's other print formats
        tried_pairs = {(r["retailer"], r["isbn"]) for r in looked}
        patterns = dict(retailers)
        leads = {}
        for r in looked:
            for o in r.get("offers") or []:
                alt = o.get("related_print_isbn")
                if alt and alt not in rejected and (r["retailer"], alt) not in tried_pairs:
                    leads[(r["retailer"], alt)] = r["isbn"]
        for (retailer, alt), origin in list(leads.items())[:MAX_EDITIONS]:
            rec = fetch_offers(retailer, patterns[retailer].format(isbn=alt), alt, market, title, refresh=refresh, offline=offline)
            tried += 1
            checked = []
            for offer in rec["offers"]:
                o = dict(offer)
                if o["verified"]:
                    issue = _special_edition([o.get("name") or "", rec.get("final_url") or ""], graphic, large_print, translation, indexed)
                    if issue or not re.fullmatch(r"Hardcover|Hardback|Paperback|Softcover", o.get("format") or "", re.I):
                        o.update(verified=False, rejected_because=[issue or "physical binding not confirmed"])
                checked.append(o)
                if o["verified"] and (best is None or Decimal(o["amount"]) < Decimal(best["amount"])):
                    best = {**o, "retailer": retailer, "url": rec.get("final_url") or rec["url"], "isbn": alt,
                            "retrieved_at": rec["retrieved_at"], "edition_year": None}
            looked.append({**rec, "offers": checked, "edition_source": "retailer print format of the same work",
                           "related_to_isbn": origin})
    if wanted and best and other_binding(best):
        # Every Man's Bible (practice runs, 2026-11-20): a leather-like Bible was priced at the 34.99 hardcover. A
        # replacement is an equivalent new copy: same work and translation, same binding type; colour is not compared.
        same = [{**o, "retailer": r["retailer"], "url": o.get("url") or r.get("final_url") or r["url"], "isbn": r["isbn"],
                 "retrieved_at": r["retrieved_at"], "edition_year": r.get("edition_year")}
                for r in looked for o in r.get("offers") or [] if o["verified"] and binding_class(o) == wanted]
        if same:
            best = min(same, key=lambda o: Decimal(o["amount"]))
            best["binding_basis"] = f"binding seen on the spine: {wanted.replace('_', '-')}; cheapest equivalent edition with that binding"
        else:
            # Practice run 6 (2026-11-20): a leather-like Bible was priced at a 5.99 paperback outreach edition, the
            # only one found. Another binding is not an equivalent copy: no price.
            best, binding_refusal = None, (f"binding seen on the spine is {wanted.replace('_', '-')}; "
                                           f"no edition with that binding was found on sale")
    statuses = {l["status"] for l in looked}
    if best:
        status = "priced"
    elif binding_refusal:
        status = "no_equivalent_binding"
    elif not eds and not looked:
        status = "no_edition_with_isbn"
    elif statuses and statuses <= {"blocked", "error"}:
        status = "provider_failed"
    else:
        status = "no_offer_found"
    return {"status": status, "best": best, "comparables": looked, "editions_considered": tried, "reason": binding_refusal,
            "rejected_isbns": sorted(rejected)}


def _publisher_evidence(book):
    readings = [book["observed"].get("publisher_text")]
    readings.extend(s.get("publisher_text") for s in book.get("sightings", [])
                    if s.get("text_verified") is not False)
    return " / ".join(dict.fromkeys(value for value in readings if value)) or None


def value_book(book: dict, market: str, *, refresh=False, offline=False, foreign=("US", "GB")) -> dict:
    """Replacement / used values for one identified book, plus appraisal routing."""
    ident = book.get("identification") or {}
    out = {"replacement_cost": None, "used_value": None, "pricing": {}, "appraisal_reasons": []}
    cues = " ".join(book["observed"].get("edition_cues") or []) + " " + (book["observed"].get("visible_text") or "")
    if EDITION_CUES.search(cues):
        out["appraisal_reasons"].append(f"edition/rarity cue on the spine: {EDITION_CUES.search(cues).group(0)!r}")
    if ident.get("first_publish_year") and ident["first_publish_year"] < 1900:
        out["appraisal_reasons"].append(f"first published {ident['first_publish_year']} (antiquarian)")
    if book["status"] != "identified" or not ident.get("work_key"):
        out["pricing"] = {"status": "not_identified"}
        return out
    evidence = {"publisher": _publisher_evidence(book), "author": book.get("author"),
                "known_isbns": tuple(ident.get("gb_isbns") or ()),
                "graphic": bool(GRAPHIC_EDITION.search(cues)), "large_print": bool(LARGE_PRINT.search(cues)),
                "translation": frozenset(translations(cues)),
                "indexed": bool(re.search(r"(?<!non-)\bindexed\b", cues, re.I)),
                "binding": book["observed"].get("binding"),
                "refresh": refresh, "offline": offline}
    local = price_work(ident["work_key"], book.get("title"), market, **evidence)
    out["pricing"] = {"market": market, **{k: local[k] for k in ("status", "editions_considered", "comparables")}}
    best, converted = local["best"], None
    if not best and local["status"] != "provider_failed":
        for other in [m for m in foreign if m != market]:
            f = price_work(ident["work_key"], book.get("title"), other, rejected_isbns=local["rejected_isbns"], **evidence)
            out["pricing"].setdefault("foreign_comparables", []).extend(f["comparables"])
            if f["best"]:
                try:
                    converted = fx.convert(Decimal(f["best"]["amount"]), f["best"]["currency"], CURRENCY.get(market, market), offline=offline)
                    best = f["best"]
                except Exception as e:
                    out["pricing"]["fx_error"] = type(e).__name__
                break
    if best:
        amount = Decimal(converted["amount"]) if converted else Decimal(best["amount"])
        out["replacement_cost"] = {
            "amount": str(amount), "currency": CURRENCY.get(market), "source": best["retailer"], "url": best["url"],
            "retrieved_at": best["retrieved_at"], "converted": bool(converted),
            "original": {"amount": best["amount"], "currency": best["currency"]} if converted else None,
            "fx": converted, "condition": "new", "price_type": "asking price (retail listing)",
            "match_basis": f"same work, ISBN {best['isbn']} ({best.get('edition_year') or 'year unknown'} edition) - an "
                           f"equivalent copy, not necessarily the claimant's edition"
                           + (f"; {best['binding_basis']}" if best.get("binding_basis") else "")}
        if amount > APPRAISAL_THRESHOLD:
            out["appraisal_reasons"].append(f"replacement {amount} {CURRENCY.get(market)} above the {APPRAISAL_THRESHOLD} threshold")
    out["used_value_status"] = "no_source: used market values require a separate used-price lookup"
    return out


def lookup_key(b):
    work = (b.get("identification") or {}).get("work_key") if b["status"] == "identified" else None
    obs = b["observed"]
    return (work or b["id"], _publisher_evidence(b), obs.get("visible_text"), tuple(obs.get("edition_cues") or []),
            tuple((b.get("identification") or {}).get("gb_isbns") or ()), b.get("author"), obs.get("binding"))


def value_books(books: list[dict], market: str, *, refresh=False, offline=False, workers: int = 4) -> dict:
    """Price every identified physical book (one lookup per work, shared by copies)."""
    by_work = {}
    for b in books:
        by_work.setdefault(lookup_key(b), b)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(by_work, pool.map(lambda b: value_book(b, market, refresh=refresh, offline=offline), by_work.values())))
    out = {}
    for b in books:
        out[b["id"]] = results[lookup_key(b)]
    return {"by_book": out, "seconds": round(time.monotonic() - t0, 1), "market": market}


def second_country_comparison(books, market, local, *, offline, refresh=False):
    other = "GB" if market == "US" else "US"
    identified = [b for b in books if b["status"] == "identified"][:SECOND_COUNTRY_BOOKS]
    foreign = value_books(identified, other, offline=offline, refresh=refresh)
    rows = []
    for b in identified:
        row = {"book_id": b["id"], "title": b["title"]}
        for key, valuations in (("local", local), ("other", foreign)):
            value = valuations["by_book"][b["id"]]
            row[key] = value["replacement_cost"] or {"missing": value["pricing"].get("status")}
        rows.append(row)
    return {"market": other, "currency": CURRENCY[other], "books": rows}
