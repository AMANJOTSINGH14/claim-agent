"""Fetch a retailer page politely and extract the offer it actually shows.

- robots.txt is checked before every fetch; disallowed URLs are never requested
- offers come from schema.org JSON-LD (Product/Book + Offer) or product price meta tags
- nothing is inferred by a model: a price exists only if the page states it
"""
from __future__ import annotations

import json
import re
import time
import urllib.robotparser
from dataclasses import asdict, dataclass, field
from urllib.parse import urlparse

import httpx

USER_AGENT = "LibraryClaimAgent/0.1 (insurance inventory price verification; low volume)"
_robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}


def robots_allows(url: str) -> bool | None:
    """True/False from robots.txt; None if robots.txt could not be read (treated as not allowed)."""
    host = "{0.scheme}://{0.netloc}".format(urlparse(url))
    if host not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = httpx.get(host + "/robots.txt", headers={"User-Agent": USER_AGENT}, timeout=15, follow_redirects=True)
            if r.status_code >= 400:
                rp.parse([])            # no robots.txt => everything allowed
            else:
                rp.parse(r.text.splitlines())
            _robots[host] = rp
        except httpx.HTTPError:
            _robots[host] = None
    rp = _robots[host]
    return None if rp is None else rp.can_fetch(USER_AGENT, url)


@dataclass
class PageOffer:
    source: str                         # "json-ld" | "meta"
    name: str | None = None
    isbn: str | None = None
    gtin: str | None = None
    sku: str | None = None
    book_format: str | None = None
    price: str | None = None            # kept as the page's string; parsed with Decimal by callers
    currency: str | None = None
    condition: str | None = None        # schema.org itemCondition (NewCondition / UsedCondition ...)
    availability: str | None = None
    seller: str | None = None
    url: str | None = None
    variant_group: int | None = None


@dataclass
class PageResult:
    url: str
    retrieved_at: str
    robots_allowed: bool | None
    status: int | None = None
    final_url: str | None = None
    error: str | None = None
    title: str | None = None
    expected_id_on_page: bool | None = None   # the ISBN / article number we asked for appears in the page or final URL
    offers: list[PageOffer] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _short(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, dict):
        v = v.get("name") or v.get("@id") or v.get("url")
    return str(v).rsplit("/", 1)[-1] if isinstance(v, str) and v.startswith("http") else (str(v) if v is not None else None)


def _walk(node):
    if isinstance(node, list):
        for n in node:
            yield from _walk(n)
    elif isinstance(node, dict):
        yield node
        for key in ("@graph", "mainEntity", "workExample", "itemListElement", "item", "hasVariant"):
            if key in node:
                yield from _walk(node[key])


def extract_offers(html: str) -> list[PageOffer]:
    offers: list[PageOffer] = []
    next_group = 0
    for block in re.findall(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', html, re.S | re.I):
        try:
            data = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        nodes = list(_walk(data))
        groups = {}
        for node in nodes:
            if node.get("@type") == "ProductGroup" and isinstance(node.get("hasVariant"), list):
                next_group += 1
                groups.update({id(child): next_group for child in node["hasVariant"] if isinstance(child, dict)})
        for node in nodes:
            types_ = node.get("@type")
            types_ = types_ if isinstance(types_, list) else [types_]
            if not any(t in ("Product", "Book", "IndividualProduct", "ProductModel") for t in types_):
                continue
            raw_offers = node.get("offers") or []
            for o in _walk(raw_offers):
                if o.get("@type") not in ("Offer", "AggregateOffer", None):
                    continue
                spec = o.get("priceSpecification") or {}
                if isinstance(spec, list):
                    spec = next((s for s in spec if isinstance(s, dict) and s.get("price") is not None), {})
                price = o.get("price", o.get("lowPrice"))
                if price is None:
                    price = spec.get("price")
                offers.append(PageOffer(
                    source="json-ld", name=node.get("name"), isbn=_short(node.get("isbn")),
                    gtin=_short(node.get("gtin13") or node.get("gtin") or o.get("gtin13")), sku=_short(node.get("sku") or o.get("sku")),
                    book_format=_short(node.get("bookFormat")), price=None if price is None else str(price),
                    currency=o.get("priceCurrency") or spec.get("priceCurrency"),
                    condition=_short(o.get("itemCondition")), availability=_short(o.get("availability")),
                    seller=_short(o.get("seller")), url=o.get("url") or node.get("url"),
                    variant_group=groups.get(id(node))))
    if not offers:
        amount = re.search(r'<meta[^>]+(?:property|name)=["\'](?:product|og):price:amount["\'][^>]+content=["\']([^"\']+)', html, re.I)
        cur = re.search(r'<meta[^>]+(?:property|name)=["\'](?:product|og):price:currency["\'][^>]+content=["\']([^"\']+)', html, re.I)
        if amount:
            offers.append(PageOffer(source="meta", price=amount.group(1), currency=cur.group(1) if cur else None))
    return offers


def fetch(url: str, *, expect_id: str | None = None, timeout: float = 20.0) -> PageResult:
    res = PageResult(url=url, retrieved_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), robots_allowed=robots_allows(url))
    if not res.robots_allowed:
        res.error = "not fetched: robots.txt disallows or unreadable"
        return res
    try:
        r = httpx.get(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml",
                                    "Accept-Language": "en"}, timeout=timeout, follow_redirects=True)
    except httpx.HTTPError as e:
        res.error = f"{type(e).__name__}"
        return res
    res.status, res.final_url = r.status_code, str(r.url)
    m = re.search(r"<title[^>]*>(.*?)</title>", r.text, re.S | re.I)
    res.title = re.sub(r"\s+", " ", m.group(1)).strip()[:160] if m else None
    if r.status_code >= 400:
        res.error = f"HTTP {r.status_code}"
        return res
    res.offers = extract_offers(r.text)
    if expect_id:
        compact = re.sub(r"[-.\s]", "", r.text)
        res.expected_id_on_page = expect_id in compact or expect_id in res.final_url.replace(".", "")
    return res
