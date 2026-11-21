"""Mocked retailer variants. The selected format and price must belong to the same product."""
import json

from app.pricing import books, web


def test_digital_variant_cannot_be_reaccepted_as_an_anonymous_offer():
    def variant(isbn, fmt, amount):
        return {"@type": "Product", "sku": isbn, "bookFormat": f"https://schema.org/{fmt}",
                "offers": {"@type": "Offer", "price": amount, "priceCurrency": "USD"}}
    digital = variant("9780000000019", "EBook", "8.99")
    paper = variant("9780000000026", "Paperback", "19.99")
    body = [{"@type": "ProductGroup", "hasVariant": [digital, paper]},
            {"@type": "Product", "offers": digital["offers"]}]
    page = web.PageResult(url="https://example.com/test", retrieved_at="2026-11-20", robots_allowed=True,
                          expected_id_on_page=True,
                          offers=web.extract_offers('<script type="application/ld+json">' + json.dumps(body) + '</script>'))
    assert not any(o["verified"] for o in books.check_offer(page, digital["sku"], "US", "Book"))
    valid = [o for o in books.check_offer(page, paper["sku"], "US", "Book") if o["verified"]]
    assert len(valid) == 1 and valid[0]["format"] == "Paperback" and valid[0]["amount"] == "19.99"


def test_indexed_requires_visible_support():
    assert books._special_edition(["Study edition (Indexed)"], False, False)
    assert books._special_edition(["Study edition (Indexed)"], False, False, indexed=True) is None
    assert books._special_edition(["Study edition (non-indexed)"], False, False) is None


def test_print_alternative_requires_its_own_confirmed_offer(monkeypatch):
    ebook, paper = "9780000000019", "9780000000026"
    related = web.PageResult(url="https://example.com/e", retrieved_at="fixture", robots_allowed=True,
        offers=[web.PageOffer("json-ld", name="A Book", sku=ebook, book_format="EBook", currency="USD", price="3", variant_group=1),
                web.PageOffer("json-ld", name="A Book (Paperback)", sku=paper, book_format="Paperback", currency="USD", price="15", variant_group=1),
                web.PageOffer("json-ld", name="A Book", sku="9780000000040", book_format="Paperback", currency="USD", price="1", variant_group=2)])
    monkeypatch.setattr(books, "RETAILERS", {"US": [("Example", "https://example.com/{isbn}")]})
    monkeypatch.setattr(books, "editions", lambda *a, **k: [{"isbn": ebook, "year": 2023, "format": None}])
    monkeypatch.setattr(books, "sibling_editions", lambda *a, **k: [], raising=False)
    monkeypatch.setattr(books, "google_editions", lambda *a, **k: [])
    confirmed = web.PageOffer("json-ld", name="A Book", sku=paper, book_format="Paperback", currency="USD", price="16")
    def fetch(retailer, url, isbn, market, title, **kwargs):
        page = related if isbn == ebook else web.PageResult(url=url, retrieved_at="fixture", robots_allowed=True, offers=[confirmed])
        return {"offers": books.check_offer(page, isbn, market, title), "status": "fetched", "url": url,
                "retailer": retailer, "isbn": isbn, "retrieved_at": "fixture"}
    monkeypatch.setattr(books, "fetch_offers", fetch)
    price = lambda: books.price_work("/works/test", "A Book", "US", offline=True)
    best = price()["best"]
    assert (best["isbn"], best["amount"]) == (paper, "16")
    confirmed.book_format = "EBook"
    assert price()["best"] is None
