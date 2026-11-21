"""Book valuation rules with fake retailer pages (no network). Label: unit."""
from decimal import Decimal

import pytest

from app import cache, packet
from app.pricing import books, fx, web

ISBN_A, ISBN_B = "9780000000001", "9780000000002"


def page(offers, url="https://x.test/p", expected_on_page=True):
    return web.PageResult(url=url, retrieved_at="2026-11-19T10:00:00-0500", robots_allowed=True, status=200, final_url=url,
                          title="T", expected_id_on_page=expected_on_page, offers=[web.PageOffer(source="json-ld", **o) for o in offers])


def no_network(*a, **k):
    """Unit tests never reach Open Library: the duplicate-records lookup calls it directly."""
    raise books.httpx.ConnectError("no network in unit tests")


TWO_STORES = {"US": [("Bookshop.org", books.STORES["Bookshop.org"]), ("Barnes & Noble", books.STORES["Barnes & Noble"])],
              "GB": [("Bookshop.org UK", books.STORES["Bookshop.org UK"])]}


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """The rules below are checked across two US stores (lowest offer, one store's page vetoing an edition); the app
    itself uses one store per market (test_one_store_per_market)."""
    monkeypatch.setattr(books, "RETAILERS", TWO_STORES)
    monkeypatch.setattr(books.httpx, "get", no_network)
    monkeypatch.setattr(cache, "ROOT", tmp_path / "cache")
    monkeypatch.setattr(books.time, "sleep", lambda s: None)
    pages = {}
    monkeypatch.setattr(books.web, "fetch", lambda url, expect_id=None, timeout=20: pages.get(url) or web.PageResult(
        url=url, retrieved_at="2026-11-19T10:00:00-0500", robots_allowed=True, status=404, final_url=url, error="HTTP 404"))
    monkeypatch.setattr(books, "editions", lambda work, offline=False: [{"isbn": ISBN_A, "year": 2020, "format": "Paperback"},
                                                                        {"isbn": ISBN_B, "year": 2001, "format": "Hardcover"}])
    from app import catalogue
    monkeypatch.setattr(catalogue, "gb_search", lambda q, **k: {"items": [], "source": "unavailable", "reason": "test: no Google Books"})
    monkeypatch.setattr(fx, "rates", lambda offline=False: {"date": "2026-11-18", "source": fx.URL,
                                                            "eur": {"EUR": Decimal(1), "USD": Decimal("1.0968"), "GBP": Decimal("0.83290")}})
    return pages


def book(**kw):
    return {"id": "pb-0001", "status": "identified", "title": "A Book", "identification": {"work_key": "/works/OL1W", "first_publish_year": 2001},
            "observed": {"edition_cues": [], "visible_text": "A Book"}, **kw}


def us(isbn):
    return books.RETAILERS["US"][0][1].format(isbn=isbn), books.RETAILERS["US"][1][1].format(isbn=isbn)


def test_lowest_verified_new_offer_with_url_date_and_all_comparables(world):
    bs, bn = us(ISBN_A)
    world[bs] = page([{"isbn": ISBN_A, "price": "25.16", "currency": "USD", "condition": "NewCondition", "name": "A Book"}], bs)
    world[bn] = page([{"price": "22.00", "currency": "USD", "condition": "NewCondition", "name": "A Book"}], bn)
    v = books.value_book(book(), "US")
    rc = v["replacement_cost"]
    assert (rc["amount"], rc["source"], rc["url"], rc["converted"]) == ("22.00", "Barnes & Noble", bn, False)
    assert rc["retrieved_at"] and "ISBN 9780000000001" in rc["match_basis"] and rc["price_type"].startswith("asking")
    assert len(v["pricing"]["comparables"]) == 2 and v["used_value"] is None and "no_source" in v["used_value_status"]


def test_bundle_wrong_edition_and_wrong_market_are_rejected(world):
    bs, bn = us(ISBN_A)
    world[bs] = page([{"isbn": ISBN_A, "price": "60", "currency": "USD", "condition": "NewCondition", "name": "A Book 5-Book Box Set"},
                      {"isbn": "9789999999999", "price": "9", "currency": "USD", "condition": "NewCondition", "name": "A Book"}], bs)
    world[bn] = page([{"price": "18", "currency": "GBP", "condition": "NewCondition", "name": "A Book"}], bn)
    v = books.value_book(book(), "US")
    reasons = [o["rejected_because"] for c in v["pricing"]["comparables"] for o in c["offers"]]
    assert ["bundle / box set"] in reasons and ["different edition/ISBN"] in reasons and ["wrong market currency (GBP)"] in reasons
    assert v["replacement_cost"] is None and v["pricing"]["status"] == "no_offer_found"


def test_foreign_offer_is_converted_at_a_dated_rate_and_flagged(world):
    uk = books.RETAILERS["GB"][0][1].format(isbn=ISBN_A)
    world[uk] = page([{"isbn": ISBN_A, "price": "18.04", "currency": "GBP", "condition": "NewCondition", "name": "A Book"}], uk)
    v = books.value_book(book(), "US")
    rc = v["replacement_cost"]
    assert rc["converted"] is True and rc["original"] == {"amount": "18.04", "currency": "GBP"}
    assert rc["fx"]["rate_date"] == "2026-11-18" and rc["amount"] == str((Decimal("18.04") * Decimal("1.0968") / Decimal("0.83290")).quantize(Decimal("0.01")))
    import json; json.dumps(rc)                                         # regression: Decimal broke saving the sweep (2026-11-19)


def test_one_retailer_identifies_an_adaptation_for_both_offers(world):
    bs, bn = us(ISBN_A)
    def listing(isbn, name):
        return page([{"isbn": isbn, "price": "12", "currency": "USD", "condition": "NewCondition", "name": name}])
    world[bs] = listing(ISBN_A, "A Book")
    world[bn] = listing(ISBN_A, "A Book: A Graphic Novel")
    world[us(ISBN_B)[0]] = listing(ISBN_B, "A Book")
    v = books.value_book(book(), "US")
    assert ISBN_B in v["replacement_cost"]["match_basis"]
    assert all(not offer["verified"] for rec in v["pricing"]["comparables"] if rec["isbn"] == ISBN_A for offer in rec["offers"])
    graphic = book(observed={"visible_text": "A Book: A Graphic Novel"})
    assert ISBN_A in books.value_book(graphic, "US")["replacement_cost"]["match_basis"]


def test_visible_publisher_is_tried_before_newer_editions(world, monkeypatch):
    candidates = [{"isbn": ISBN_A, "year": 2020, "format": None, "publishers": ["Another Press"]}] * 6
    candidates.append({"isbn": ISBN_B, "year": 2001, "format": "Paperback", "publishers": ["Older Press"]})
    monkeypatch.setattr(books, "editions", lambda work, offline=False: candidates)
    for isbn in (ISBN_A, ISBN_B):
        world[us(isbn)[0]] = page([{"isbn": isbn, "price": "12", "currency": "USD", "name": "A Book"}])
    v = books.value_book(book(observed={"visible_text": "A Book", "publisher_text": "OLDER PRESS"}), "US")
    assert ISBN_B in v["replacement_cost"]["match_basis"]


def test_provider_failure_is_not_reported_as_a_missing_offer(world, monkeypatch):
    monkeypatch.setattr(books.web, "fetch", lambda url, expect_id=None, timeout=20: web.PageResult(
        url=url, retrieved_at="t", robots_allowed=True, status=403, final_url=url, error="HTTP 403"))
    v = books.value_book(book(), "US")
    assert v["pricing"]["status"] == "provider_failed" and v["replacement_cost"] is None


def test_appraisal_routing_and_totals_exclusion(world):
    bs, _ = us(ISBN_A)
    world[bs] = page([{"isbn": ISBN_A, "price": "480.00", "currency": "USD", "condition": "NewCondition", "name": "A Book"}], bs)
    v = books.value_book(book(), "US")
    assert any("above the 250 threshold" in r for r in v["appraisal_reasons"])
    old = books.value_book(book(identification={"work_key": "/works/OL1W", "first_publish_year": 1851}), "US")
    assert any("antiquarian" in r for r in old["appraisal_reasons"])
    cue = books.value_book(book(observed={"edition_cues": ["First Edition"], "visible_text": "A Book"}), "US")
    assert any("edition/rarity cue" in r for r in cue["appraisal_reasons"])
    rows = [{"id": "a", "status": "needs_appraisal", "replacement_cost": {"amount": "480.00"}, "used_value": None},
            {"id": "b", "status": "identified", "replacement_cost": {"amount": "10.10"}, "used_value": None},
            {"id": "c", "status": "identified", "replacement_cost": {"amount": "0.20"}, "used_value": None}]
    t = packet.compute_totals(rows, [])
    assert t["books_replacement_cost"] == "10.30"                        # the appraisal row's reference price never counts
    assert {"ref_id": "a", "field": "replacement_cost", "reason": "needs appraisal"} in t["excluded_from_totals"]


def test_cached_offer_is_reused_with_its_original_date(world):
    bs, bn = us(ISBN_A)
    world[bs] = page([{"isbn": ISBN_A, "price": "25.16", "currency": "USD", "condition": "NewCondition", "name": "A Book"}], bs)
    first = books.value_book(book(), "US")
    world.clear()                                                      # retailer now unreachable: answers come from the cache
    again = books.value_book(book(), "US")
    assert again["replacement_cost"] == first["replacement_cost"]
    assert {c["cache"] for c in again["pricing"]["comparables"]} == {"hit"}


def test_publisher_read_across_spine_lines_still_picks_its_edition(world, monkeypatch):
    """Practice run 5: "BANTAM / BOOKS / NONFICTION" did not match the catalogue's "Bantam Books" exactly, so a
    different edition (23.29 instead of 9.31) was priced."""
    candidates = [{"isbn": ISBN_A, "year": 2020, "format": None, "publishers": ["Another Press"]}] * 6
    candidates.append({"isbn": ISBN_B, "year": 2001, "format": "Paperback", "publishers": ["Older Books"]})
    monkeypatch.setattr(books, "editions", lambda work, offline=False: candidates)
    for isbn in (ISBN_A, ISBN_B):
        world[us(isbn)[0]] = page([{"isbn": isbn, "price": "12", "currency": "USD", "name": "A Book"}])
    v = books.value_book(book(observed={"visible_text": "A Book", "publisher_text": "OLDER / BOOKS / NONFICTION"}), "US")
    assert ISBN_B in v["replacement_cost"]["match_basis"]
    assert books._imprint_words("Bantam Books") == books._imprint_words("BANTAM / BOOKS / NONFICTION") == {"bantam"}


def test_a_large_print_edition_is_not_priced_unless_the_spine_says_large_print(world):
    """Practice runs 4-7: the Bible was priced at its Large Print TuTone edition (74.55) against the claimant's
    standard edition (59.99); nothing on the spine said large print."""
    bs, bn = us(ISBN_A)
    world[bs] = page([{"isbn": ISBN_A, "price": "74.55", "currency": "USD", "condition": "NewCondition",
                       "name": "Every Man's Bible NLT, Large Print TuTone"}])
    world[us(ISBN_B)[0]] = page([{"isbn": ISBN_B, "price": "59.99", "currency": "USD", "name": "Every Man's Bible NLT"}])
    v = books.value_book(book(), "US")
    assert v["replacement_cost"]["amount"] == "59.99" and ISBN_B in v["replacement_cost"]["match_basis"]
    rejected = [o for rec in v["pricing"]["comparables"] if rec["isbn"] == ISBN_A for o in rec["offers"]]
    assert rejected and all("large-print" in " ".join(o["rejected_because"]) for o in rejected)
    big = book(observed={"visible_text": "Every Man's Bible / LARGE PRINT", "edition_cues": []})
    assert books.value_book(big, "US")["replacement_cost"]["amount"] == "74.55"          # spine says large print: that edition


def test_an_edition_in_another_bible_translation_is_not_the_claimants(world):
    """Practice run 7 replay: the spine said NLT, and an NIV edition was priced instead."""
    world[us(ISBN_A)[0]] = page([{"isbn": ISBN_A, "price": "55.91", "currency": "USD", "name": "Every Man's Bible NIV, Deluxe"}])
    world[us(ISBN_B)[0]] = page([{"isbn": ISBN_B, "price": "59.99", "currency": "USD", "name": "Every Man's Bible NLT"}])
    v = books.value_book(book(observed={"visible_text": "NLT / every man's Bible", "edition_cues": []}), "US")
    assert v["replacement_cost"]["amount"] == "59.99"
    assert books.translations("NKJV / NEW / KING JAMES / VERSION / HOLY / BIBLE") == {"NKJV"}
    assert books.value_book(book(), "US")["replacement_cost"]["amount"] == "55.91"     # no translation on the spine


def test_the_lowest_price_among_the_newest_editions_wins_not_the_first_binding_listed(world, monkeypatch):
    """Practice run 7: four editions from 2019; the hardcover (26.09) was listed first and would have been taken,
    the paperback was 17.70. An older edition is not compared once a newer one is on sale."""
    isbn_c = "9780000000003"
    monkeypatch.setattr(books, "editions", lambda work, offline=False: [
        {"isbn": ISBN_A, "year": 2019, "format": "Hardcover"}, {"isbn": isbn_c, "year": 2019, "format": None},
        {"isbn": ISBN_B, "year": 2001, "format": "Paperback"}])
    world[us(ISBN_A)[0]] = page([{"isbn": ISBN_A, "price": "26.09", "currency": "USD", "name": "A Book"}])
    world[us(isbn_c)[0]] = page([{"isbn": isbn_c, "price": "17.70", "currency": "USD", "name": "A Book"}])
    world[us(ISBN_B)[0]] = page([{"isbn": ISBN_B, "price": "9.00", "currency": "USD", "name": "A Book"}])
    rc = books.value_book(book(), "US")["replacement_cost"]
    assert rc["amount"] == "17.70" and isbn_c in rc["match_basis"]


def test_duplicate_catalogue_records_supply_current_editions_only_with_the_spine_publisher(world, monkeypatch):
    """Practice run 7: the matched record held only a 2001 hardcover no shop sells; the current editions were on
    other records of the same book. They are used only when the spine's publisher matches them."""
    isbn_new = "9780000000004"
    by_work = {"/works/OL1W": [{"isbn": ISBN_B, "year": 2001, "format": "Hardcover", "publishers": ["Crossway Books"]}],
               "/works/OL2W": [{"isbn": isbn_new, "year": 2019, "format": None, "publishers": ["Crossway"]}],
               "/works/OL3W": [{"isbn": ISBN_A, "year": 2020, "format": None, "publishers": ["Other House"]}]}
    monkeypatch.setattr(books, "editions", lambda work, offline=False: by_work.get(work, []))
    docs = [{"key": "/works/OL1W", "title": "A Book", "author_name": ["Jo Writer"]},
            {"key": "/works/OL2W", "title": "A Book (Updated Edition)", "author_name": ["Jo Writer"]},
            {"key": "/works/OL3W", "title": "A Book", "author_name": ["Jo Writer"]},
            {"key": "/works/OL4W", "title": "A Book Study Guide", "author_name": ["Jo Writer"]},
            {"key": "/works/OL5W", "title": "A Book", "author_name": ["Someone Else"]}]

    class Reply:
        def json(self):
            return {"docs": docs}
    monkeypatch.setattr(books.httpx, "get", lambda *a, **k: Reply())
    for isbn, price in ((isbn_new, "17.70"), (ISBN_A, "5.00")):
        world[us(isbn)[0]] = page([{"isbn": isbn, "price": price, "currency": "USD", "name": "A Book"}])
    spine = {"visible_text": "CROSSWAY / Writer / A BOOK", "publisher_text": "CROSSWAY", "edition_cues": []}
    v = books.value_book(book(author="Jo Writer", observed=spine), "US")
    assert v["replacement_cost"]["amount"] == "17.70" and isbn_new in v["replacement_cost"]["match_basis"]
    assert {c.get("edition_source") for c in v["pricing"]["comparables"]} >= {"openlibrary-duplicate"}
    no_publisher = books.value_book(book(author="Jo Writer"), "US")
    assert no_publisher["replacement_cost"] is None and no_publisher["pricing"]["status"] == "no_offer_found"


def test_one_store_per_market():
    """Operator's decision (2026-11-20): every US price comes from one store, the one the hand-checked list uses."""
    assert [name for name, _ in books.RETAILERS["US"]] == ["Barnes & Noble"]
    assert all(len(stores) == 1 for stores in books.RETAILERS.values())


def test_translation_lookup_accepts_only_the_same_title_and_visible_translation(world, monkeypatch):
    import httpx
    docs = [{"title": "XYZ A Book", "key": "/works/first"}, {"title": "A Book NKJV", "key": "/works/right"},
            {"title": "NKJV A Book for Children", "key": "/works/wrong"}]
    monkeypatch.setattr(books.httpx, "get", lambda url, **kw: httpx.Response(
        200, json={"docs": docs}, request=httpx.Request("GET", url)))
    def editions(work, offline=False):
        assert work == "/works/right"
        return [{"title": "A Book NKJV", "year": 2022, "isbn": ISBN_A, "publishers": ["Thomas Nelson"]},
                {"title": "A Book NIV", "isbn": ISBN_B, "publishers": ["Thomas Nelson"]},
                {"title": "A Book NKJV", "year": 2023, "isbn": "9780000000005", "publishers": ["Other House"]}]
    monkeypatch.setattr(books, "editions", editions)
    assert [v["isbn"] for v in books.translation_editions("A Book", {"NKJV"}, publisher="THOMAS NELSON")] == [ISBN_A]
    # practice runs: "Holy Bible" + NKJV with no publisher read matched hundreds of Bibles; never a guess
    assert books.translation_editions("A Book", {"NKJV"}) == []


def test_live_summary_returns_verified_quote_only_for_current_edition_evidence(monkeypatch):
    from concurrent.futures import Future
    from app import main
    b = book()
    b["observed"]["legibility"] = "legible"
    state = {"books": [b], "country": "US", "frames": []}
    monkeypatch.setattr(main.store, "load", lambda _: state)
    job = Future()
    monkeypatch.setitem(main._prewarmed, "fixture", {("US", books.lookup_key(b)): job})
    quotes = lambda: main.inventory_summary("fixture")["book_replacement_quotes"]
    assert quotes() == []
    job.set_result({"replacement_cost": {"currency": "USD", "amount": "15", "source": "Barnes & Noble",
                                         "url": "https://www.barnesandnoble.com/w/?ean=9780000000001"}})
    assert [(q["source"], q["amount"]) for q in quotes()] == [("Barnes & Noble", "15")]
    b["observed"]["edition_cues"] = ["Large Print"]
    assert quotes() == []


def test_the_binding_seen_on_the_spine_picks_the_equivalent_edition(world, monkeypatch):
    """Practice runs (2026-11-20): a leather-like Bible was priced at the 34.99 hardcover; the leather-like edition of
    the same work and translation was 59.99. Colour is not compared; without a clear binding nothing changes."""
    monkeypatch.setattr(books, "editions", lambda work, offline=False: [{"isbn": ISBN_A, "year": 2016, "format": None},
                                                                        {"isbn": ISBN_B, "year": 2016, "format": None}])
    world[us(ISBN_A)[0]] = page([{"isbn": ISBN_A, "price": "34.99", "currency": "USD", "name": "A Bible NLT (Hardcover)",
                                  "book_format": "Hardcover"}])
    world[us(ISBN_B)[0]] = page([{"isbn": ISBN_B, "price": "59.99", "currency": "USD", "book_format": "Hardcover",
                                  "name": "A Bible NLT (LeatherLike, East-West Grey)"}])

    def priced(binding):
        return books.value_book(book(observed={"visible_text": "NLT / A Bible", "edition_cues": [], "binding": binding}), "US")["replacement_cost"]
    leather = priced("leather_like")
    assert leather["amount"] == "59.99" and ISBN_B in leather["match_basis"] and "binding seen on the spine" in leather["match_basis"]
    assert priced("hardcover")["amount"] == "34.99" and priced("unclear")["amount"] == "34.99" and priced(None)["amount"] == "34.99"
    assert priced("paperback")["amount"] == "34.99"                     # only leather-like selects: hard to misjudge on a spine
    monkeypatch.setattr(books, "BINDING_MATCH", False)
    assert priced("leather_like")["amount"] == "34.99"                  # off switch
    assert books.binding_class({"name": "X (Leathersoft, Burgundy)", "format": "Hardcover"}) == "leather_like"
    assert books.binding_class({"name": "X", "format": "Paperback"}) == "paperback"


def test_a_hardcover_or_paperback_reading_never_changes_the_edition(world, monkeypatch):
    """Practice run (2026-11-20): a paperback read as "hardcover" was priced at the 27.99 hardcover instead of 18.99."""
    monkeypatch.setattr(books, "editions", lambda work, offline=False: [{"isbn": ISBN_A, "year": 2019, "format": None},
                                                                        {"isbn": ISBN_B, "year": 2019, "format": None}])
    world[us(ISBN_A)[0]] = page([{"isbn": ISBN_A, "price": "27.99", "currency": "USD", "name": "A Book", "book_format": "Hardcover"}])
    world[us(ISBN_B)[0]] = page([{"isbn": ISBN_B, "price": "18.99", "currency": "USD", "name": "A Book", "book_format": "Paperback"}])
    for binding in ("hardcover", "paperback"):
        rc = books.value_book(book(observed={"visible_text": "A Book", "edition_cues": [], "binding": binding}), "US")["replacement_cost"]
        assert rc["amount"] == "18.99"


def test_a_leather_like_spine_is_not_priced_at_another_binding(world, monkeypatch):
    """Practice run 6 (2026-11-20): a leather-like Bible was priced at a 5.99 paperback, the only edition found."""
    monkeypatch.setattr(books, "editions", lambda work, offline=False: [{"isbn": ISBN_A, "year": 2019, "format": None}])
    world[us(ISBN_A)[0]] = page([{"isbn": ISBN_A, "price": "5.99", "currency": "USD", "name": "Holy Bible, Value Outreach",
                                  "book_format": "Paperback"}])
    v = books.value_book(book(observed={"visible_text": "HOLY / BIBLE", "edition_cues": [], "binding": "leather_like"}), "US")
    assert v["replacement_cost"] is None and v["pricing"]["status"] == "no_equivalent_binding"
    seen_as_paper = books.value_book(book(observed={"visible_text": "HOLY / BIBLE", "edition_cues": [], "binding": "paperback"}), "US")
    assert seen_as_paper["replacement_cost"]["amount"] == "5.99"
