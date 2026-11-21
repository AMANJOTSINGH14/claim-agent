"""Replacement ranges for non-book items (Step 6.2): comparable listings, both ends evidenced.

For an item's category, the market's IKEA category page is read (robots.txt allowed; schema.org offers on the
page). Comparables are the listed products, narrowed to those whose names share the item's keywords when at
least 3 do. LOW = the 25th-percentile listing, HIGH = the 75th-percentile listing: both are real, dated listings
with URLs. It is a comparable range for a similar new item, NOT the claimant's exact item (labelled so).
Art and portraits default to appraisal; a print (claimant's own words) may get a print range. Categories with
no comparable source (appliances, most electronics) are left unpriced and queued.
"""
from __future__ import annotations

import hashlib
import re
from decimal import Decimal, InvalidOperation

from .. import cache, store
from . import web

VERSION = "item-range-v2"
PRODUCT_PAGES = 8        # category pages list products without prices (seen 2026-11-19); read the first 8 product pages
IKEA = {
    "shelving": {"US": ["bookcases-shelving-units-st002"], "GB": ["bookcases-shelving-units-st002"]},
    "furniture:sofa": {"US": ["sofas-sectionals-fu003"], "GB": ["sofas-fu003"]},
    "furniture:armchair": {"US": ["armchairs-chaises-fu006"], "GB": ["armchairs-fu006"]},
    "furniture:chair": {"US": ["dining-chairs-25219"], "GB": ["dining-chairs-25219"]},
    "furniture:desk": {"US": ["desks-computer-desks-20649"], "GB": ["desks-computer-desks-20649"]},
    "furniture:table": {"US": ["accent-tables-10705", "dining-tables-21825"], "GB": ["console-tables-16246", "dining-tables-21825"]},
    "furniture:cabinet": {"US": ["display-storage-cabinets-st003"], "GB": ["cabinets-cupboards-st003"]},
    "furniture:tv": {"US": ["tv-media-furniture-10475"], "GB": ["tv-media-furniture-10475"]},
    "furniture": {"US": ["accent-tables-10705"], "GB": ["console-tables-16246"]},
    "lamp": {"US": ["lamps-light-fixtures-li002"], "GB": ["lamps-li002"]},
    "rug": {"US": ["rugs-10653"], "GB": ["rugs-10653"]},
    "decor:mirror": {"US": ["mirrors-20489"], "GB": ["mirrors-20489"]},
    "decor:clock": {"US": ["clocks-10759"], "GB": ["clocks-10759"]},
    "decor:vase": {"US": ["vases-bowls-10769"], "GB": ["vases-bowls-10769"]},
    "decor:plant": {"US": ["plants-flowers-pp003"], "GB": ["plants-flowers-pp003"]},
    "decor": {"US": ["decorative-accessories-24924"], "GB": ["decorative-accessories-24924"]},
    "print": {"US": ["wall-decor-10757"], "GB": ["wall-decor-10757"]},
    "electronics:speaker": {"US": ["bluetooth-speakers-46193"], "GB": ["bluetooth-speakers-46193"]},
}
SUB = {"furniture": ["sofa", "armchair", "chair", "desk", "table", "cabinet", "tv"], "decor": ["mirror", "clock", "vase", "plant"],
       "electronics": ["speaker"]}
CURRENCY = {"US": "USD", "GB": "GBP"}
STOP = {"the", "a", "an", "with", "and", "of", "in", "on", "white", "black", "brown", "grey", "gray", "small", "large", "wooden"}


ALIASES = {"dresser": "cabinet", "drawers": "cabinet", "chest of drawers": "cabinet", "sideboard": "cabinet",
           "cupboard": "cabinet", "wardrobe": "cabinet", "couch": "sofa", "settee": "sofa", "stool": "chair",
           "television stand": "tv", "tv stand": "tv"}


def route(category: str, description: str) -> str | None:
    d = description.lower()
    for alias, sub in ALIASES.items():
        if alias in d and sub in SUB.get(category, []):
            return f"{category}:{sub}"
    for sub in SUB.get(category, []):
        if sub in d:
            return f"{category}:{sub}"
    return category if category in IKEA else None


def category_offers(slug: str, market: str, *, refresh=False, offline=False) -> dict:
    url = f"https://www.ikea.com/{market.lower()}/en/cat/{slug}/"
    sha = hashlib.sha256(url.encode()).hexdigest()
    hit = None if refresh else cache.get("item_category", "ikea", VERSION, sha, extra={"market": market})
    if hit:
        return {**hit["response"], "cache": "hit"}
    if offline:
        return {"url": url, "status": "not_fetched_offline", "offers": [], "cache": "miss"}
    page = web.fetch(url)
    offers, sources = [], [page]
    if not page.error and not page.offers:
        import httpx
        try:
            html = httpx.get(page.final_url or url, headers={"User-Agent": web.USER_AGENT}, timeout=20, follow_redirects=True).text
        except httpx.HTTPError:
            html = ""
        links = list(dict.fromkeys(re.findall(rf"https://www\.ikea\.com/{market.lower()}/en/p/[a-z0-9-]+-s?\d+/", html)))[:PRODUCT_PAGES]
        for link in links:
            sources.append(web.fetch(link))
            import time as _t
            _t.sleep(0.5)                                   # polite
    for pg in sources:
        for o in pg.offers:
            try:
                amount = Decimal(str(o.price))
            except (InvalidOperation, TypeError):
                continue
            if o.currency == CURRENCY[market] and amount > 0 and o.name:
                offers.append({"name": o.name, "amount": str(amount), "currency": o.currency, "url": o.url or pg.final_url or pg.url})
    rec = {"url": url, "final_url": page.final_url, "retrieved_at": page.retrieved_at, "http": page.status,
           "product_pages_read": len(sources) - 1,
           "status": "fetched" if not page.error else ("blocked" if "403" in (page.error or "") or "robots" in (page.error or "") else "error"),
           "error": page.error, "offers": offers}
    cache.put("item_category", "ikea", VERSION, sha, rec, extra={"market": market}, created_at=store.now_iso())
    return {**rec, "cache": "fresh"}


def price_range(item: dict, market: str, *, refresh=False, offline=False) -> dict:
    """{"status": range|needs_appraisal|no_source|no_offer_found|provider_failed, "replacement_cost": {...}|None, ...}"""
    cat = item["category"]
    art = cat in ("portrait", "framed_art")
    if art and item.get("art_status") != "print":
        return {"status": "needs_appraisal", "replacement_cost": None,
                "reason": "artwork / portrait: original or unknown -> human appraisal"
                          + (" (claimant says original)" if item.get("art_status") == "original" else "")}
    key = "print" if art else route(cat, item.get("description") or "")
    if not key or market not in IKEA.get(key, {}):
        return {"status": "no_source", "replacement_cost": None, "reason": f"no comparable price source for {cat} in {market}"}
    pages, offers = [], []
    for slug in IKEA[key][market]:
        p = category_offers(slug, market, refresh=refresh, offline=offline)
        pages.append({k: p.get(k) for k in ("url", "status", "retrieved_at", "cache")} | {"offers_found": len(p["offers"])})
        offers += [{**o, "retrieved_at": p.get("retrieved_at")} for o in p["offers"]]
    if not offers:
        failed = pages and all(p["status"] in ("blocked", "error") for p in pages)
        return {"status": "provider_failed" if failed else "no_offer_found", "replacement_cost": None, "pages": pages}
    words = {w for w in re.findall(r"[a-z]+", (item.get("description") or "").lower()) if len(w) > 2 and w not in STOP}
    name_words = [set(re.findall(r"[a-z]+", o["name"].lower())) for o in offers]
    all_words = [o for o, nw in zip(offers, name_words) if words and words <= nw]       # e.g. "floor" AND "lamp"
    any_word = [o for o, nw in zip(offers, name_words) if words & nw]
    close = all_words if len(all_words) >= 3 else any_word
    pool = sorted(close if len(close) >= 3 else offers, key=lambda o: Decimal(o["amount"]))
    lo, hi = pool[int(0.25 * (len(pool) - 1))], pool[int(round(0.75 * (len(pool) - 1)))]
    return {"status": "range", "pages": pages, "comparables_used": len(pool), "narrowed_by_keywords": len(close) >= 3,
            "replacement_cost": {
                "low": lo["amount"], "high": hi["amount"], "currency": CURRENCY[market], "source": "IKEA (comparable new items)",
                "url": lo["url"], "retrieved_at": lo["retrieved_at"],
                "evidence": [{"end": "low", **{k: lo[k] for k in ("name", "amount", "url", "retrieved_at")}},
                             {"end": "high", **{k: hi[k] for k in ("name", "amount", "url", "retrieved_at")}}],
                "basis": ("print valuation (claimant says it is a print): " if art else "") +
                         f"25th-75th percentile of {len(pool)} comparable listings in category '{key}'; similar new item, "
                         "not the claimant's exact item"}}
