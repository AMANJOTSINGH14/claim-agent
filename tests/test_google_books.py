"""Mock run for the four books the practice runs could not price (2026-11-19), with simulated Google Books and shop
answers (no network). Label: mocked. Google Books is a second, free catalogue: used only when Open Library has no
confident match or none of its editions is on sale, and never to choose among many different books or editions."""
from decimal import Decimal

import pytest

from app import cache, catalogue
from app.pricing import books, fx, web
from tests.test_book_pricing import TWO_STORES, no_network, page, us

OLD, CURRENT = "9781581342864", "9781433599999"          # an old catalogue edition, and a current one (made-up ISBN)


def vol(vid, title, subtitle="", authors=(), publisher="", year="2019", isbn=None):
    ids = [{"type": "ISBN_13", "identifier": isbn}] if isbn else []
    return {"id": vid, "volumeInfo": {"title": title, "subtitle": subtitle, "authors": list(authors), "publisher": publisher,
                                      "publishedDate": year, "industryIdentifiers": ids, "printType": "BOOK", "language": "en"}}


@pytest.fixture()
def gb(tmp_path, monkeypatch):
    monkeypatch.setattr(books, "RETAILERS", TWO_STORES)
    monkeypatch.setattr(books.httpx, "get", no_network)
    monkeypatch.setattr(cache, "ROOT", tmp_path / "cache")
    monkeypatch.setattr(books.time, "sleep", lambda s: None)
    answers, pages = {}, {}
    monkeypatch.setattr(catalogue, "gb_search", lambda q, **k: {"items": answers.get(q, []), "source": "mock", "url": "mock://" + q,
                                                                "retrieved_at": "2026-11-19T22:30:00-0500"})
    monkeypatch.setattr(catalogue, "search", lambda title, author=None, **k: {"docs": [], "source": "mock"})
    monkeypatch.setattr(books.web, "fetch", lambda url, expect_id=None, timeout=20: pages.get(url) or web.PageResult(
        url=url, retrieved_at="2026-11-19T22:30:00-0500", robots_allowed=True, status=404, final_url=url, error="HTTP 404"))
    monkeypatch.setattr(fx, "rates", lambda offline=False: {"date": "2026-11-18", "source": fx.URL,
                                                            "eur": {"EUR": Decimal(1), "USD": Decimal("1.0968"), "GBP": Decimal("0.83290")}})
    return answers, pages


def identified(title, work_key, author=None, publisher=None, gb_isbns=()):
    return {"id": "pb-x", "status": "identified", "title": title, "author": author,
            "identification": {"work_key": work_key, "first_publish_year": 1991, "gb_isbns": list(gb_isbns)},
            "observed": {"edition_cues": [], "visible_text": title, "publisher_text": publisher}}


def test_disciplines_current_edition_found_when_the_catalogue_edition_is_no_longer_sold(gb, monkeypatch):
    answers, pages = gb
    monkeypatch.setattr(books, "editions", lambda work, offline=False: [{"isbn": OLD, "year": 2001, "format": "Paperback",
                                                                          "publishers": ["Crossway Books"]}])
    answers["intitle:disciplines of a godly man inauthor:hughes"] = [
        vol("v1", "Disciplines of a Godly Man", authors=["R. Kent Hughes"], publisher="Crossway", year="2019", isbn=CURRENT)]
    pages[us(CURRENT)[0]] = page([{"isbn": CURRENT, "price": "17.99", "currency": "USD", "condition": "NewCondition",
                                   "name": "Disciplines of a Godly Man"}])
    v = books.value_book(identified("Disciplines of a godly man", "/works/OL1W", "R. Kent Hughes", "CROSSWAY"), "US")
    assert v["replacement_cost"]["amount"] == "17.99" and CURRENT in v["replacement_cost"]["match_basis"]
    assert any(c.get("edition_source") == "googlebooks" for c in v["pricing"]["comparables"])


def test_mark_stays_unidentified_when_several_crossway_books_are_called_mark(gb):
    answers, _ = gb
    answers["intitle:mark"] = [vol("a", "Mark", "A 12-Week Study", ["Jason Meyer"], "Crossway"),
                               vol("b", "Mark", "ESV Scripture Journal", [], "Crossway"),
                               vol("c", "Mark", "Preaching the Word", ["R. Kent Hughes"], "Crossway")]
    m = catalogue.match("MARK", None, publisher_text="CROSSWAY")
    assert not m["matched"] and "3 different books" in m["google_books"]


def test_a_one_word_title_is_identified_only_with_its_publisher_and_one_match(gb):
    answers, _ = gb
    answers["intitle:mark"] = [vol("b", "Mark", "ESV Scripture Journal", [], "Crossway", isbn="9781433541087"),
                               vol("z", "Mark", "", ["Someone"], "Other House")]
    assert catalogue.match("MARK", None, publisher_text="CROSSWAY")["matched"]
    assert not catalogue.match("MARK", None)["matched"]                       # no publisher read: never a guess


def test_holy_bible_editions_are_never_picked_from_many_publishers(gb, monkeypatch):
    answers, pages = gb
    monkeypatch.setattr(books, "editions", lambda work, offline=False: [])
    answers["intitle:holy bible"] = [vol(str(i), "Holy Bible", "NKJV", [], pub, isbn=f"97807180755{i:02d}")
                                     for i, pub in enumerate(["Thomas Nelson", "Holman", "Zondervan"])]
    v = books.value_book(identified("Holy Bible", "/works/OL2W"), "US")
    assert v["replacement_cost"] is None                                          # no author or publisher: refused
    v = books.value_book(identified("Holy Bible", "/works/OL2W", publisher="Thomas Nelson"), "US")
    assert v["replacement_cost"] is None                                          # one publisher, but no offer on sale


def test_with_is_identified_from_its_subtitle_and_author(gb):
    answers, _ = gb
    answers["intitle:reimagining the way you relate to inauthor:jethani"] = [           # first 6 words of the spine title
        vol("w", "With", "Reimagining the Way You Relate to God", ["Skye Jethani"], "Thomas Nelson", "2011", "9781400202478")]
    m = catalogue.match("REIMAGINING THE WAY / YOU RELATE TO GOD", "SKYE JETHANI", publisher_text="THOMAS NELSON")
    assert m["matched"] and m["title"].startswith("With") and m["gb_isbns"] == ["9781400202478"]


def test_a_short_title_line_matches_only_when_the_other_lines_are_its_exact_subtitle(tmp_path, monkeypatch):
    """Books-only practice run (2026-11-20): "REIMAGINING THE WAY / YOU RELATE TO GOD / with" by "SKYE"."""
    monkeypatch.setattr(catalogue, "SUBTITLE_CACHE", tmp_path / "sub")
    docs = [{"key": "/works/OL1W", "title": "With", "subtitle": "Reimagining the Way You Relate to God",
             "author_name": ["Skye Jethani"], "edition_count": 3},
            {"key": "/works/OL2W", "title": "With", "author_name": ["Skye Jethani"], "edition_count": 0},
            {"key": "/works/OL3W", "title": "The Famous Five", "subtitle": "Collected Adventures",
             "author_name": ["Enid Blyton"], "edition_count": 4}]

    class Reply:
        url = "mock://openlibrary"

        def json(self):
            return {"docs": docs}
    monkeypatch.setattr(catalogue.httpx, "get", lambda *a, **k: Reply())
    m = catalogue.subtitle_match("REIMAGINING THE WAY / YOU RELATE TO GOD / with", "SKYE")
    assert m["matched"] and m["work_key"] == "/works/OL1W" and "subtitle" in m["basis"]
    assert catalogue.subtitle_match("REIMAGINING THE WAY / YOU RELATE TO GOD / with", None) is None   # no author read
    assert catalogue.subtitle_match("REIMAGINING THE WAY / with", "SKYE") is None                    # not the whole subtitle
    assert catalogue.subtitle_match("THE FAMOUS FIVE / Five on a Secret Trail", "BLYTON") is None    # series + volume title
    docs.append({**docs[0], "key": "/works/OL9W"})                                                 # two works qualify
    monkeypatch.setattr(catalogue, "SUBTITLE_CACHE", tmp_path / "sub2")
    assert catalogue.subtitle_match("REIMAGINING THE WAY / YOU RELATE TO GOD / with", "SKYE") is None
