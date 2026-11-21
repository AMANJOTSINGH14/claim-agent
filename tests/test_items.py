"""Non-book items: ranges with evidence, art handling, merging, totals (no network). Label: unit."""
import numpy as np

from app import packet, pipeline, statements
from app.pricing import items as ip, web


def cat_page(names_prices, url):
    return web.PageResult(url=url, retrieved_at="2026-11-19T10:00:00-0500", robots_allowed=True, status=200, final_url=url,
                          offers=[web.PageOffer(source="json-ld", name=n, price=str(p), currency="GBP", url=f"{url}#{i}")
                                  for i, (n, p) in enumerate(names_prices)])


def fake_fetch(pages):
    def f(url, expect_id=None, timeout=20):
        return pages.get(url) or web.PageResult(url=url, retrieved_at="t", robots_allowed=True, status=403, final_url=url, error="HTTP 403")
    return f


def test_range_has_real_listings_at_both_ends_narrowed_by_keywords(monkeypatch):
    url = "https://www.ikea.com/gb/en/cat/lamps-li002/"
    monkeypatch.setattr(ip.web, "fetch", fake_fetch({url: cat_page(
        [("HEKTAR floor lamp", 45), ("NYMÅNE floor lamp", 60), ("TOKABO table lamp", 15), ("SKAFTET floor lamp", 25),
         ("RANARP work lamp", 30), ("ÅRSTID floor lamp", 70)], url)}))
    r = ip.price_range({"category": "lamp", "description": "black floor lamp"}, "GB")
    rc = r["replacement_cost"]
    assert r["status"] == "range" and r["narrowed_by_keywords"] and r["comparables_used"] == 4      # 4 floor lamps
    assert (rc["low"], rc["high"], rc["currency"]) == ("25", "60", "GBP")
    assert [e["end"] for e in rc["evidence"]] == ["low", "high"] and all(e["url"] and e["retrieved_at"] for e in rc["evidence"])
    assert "not the claimant's exact item" in rc["basis"]


def test_art_defaults_to_appraisal_and_a_print_gets_a_print_range(monkeypatch):
    url = "https://www.ikea.com/gb/en/cat/wall-decor-10757/"
    monkeypatch.setattr(ip.web, "fetch", fake_fetch({url: cat_page([("BILD poster", 8), ("BILD poster", 12), ("BJÖRKSTA picture", 35)], url)}))
    art = {"category": "framed_art", "description": "framed landscape"}
    assert ip.price_range(art, "GB")["status"] == "needs_appraisal"
    assert ip.price_range({**art, "art_status": "original"}, "GB")["status"] == "needs_appraisal"
    r = ip.price_range({**art, "art_status": "print"}, "GB")
    assert r["status"] == "range" and r["replacement_cost"]["basis"].startswith("print valuation")


def test_no_source_and_provider_failure_are_distinguished(monkeypatch):
    monkeypatch.setattr(ip.web, "fetch", fake_fetch({}))
    assert ip.price_range({"category": "appliance", "description": "kettle"}, "GB")["status"] == "no_source"
    assert ip.price_range({"category": "rug", "description": "wool rug"}, "GB")["status"] == "provider_failed"


def test_items_merge_across_overlapping_photos_and_art_statements(tmp_path):
    stages = {"fr-1": {"items": [{"box_2d": [100, 100, 900, 400], "category": "shelving", "description": "white bookcase",
                                  "material": "wood", "brand_model": None, "confidence": 0.9},
                                 {"box_2d": [100, 600, 400, 800], "category": "framed_art", "description": "framed print",
                                  "material": None, "brand_model": None, "confidence": 0.8}]},
              "fr-2": {"items": [{"box_2d": [100, 100, 900, 400], "category": "shelving", "description": "bookcase",
                                  "material": None, "brand_model": None, "confidence": 0.7}]}}
    frames = [{"id": "fr-1", "width": 1000, "height": 1000}, {"id": "fr-2", "width": 1000, "height": 1000}]
    tr = {"frames": {"fr-1": {"component": 1, "H": np.eye(3).tolist()}, "fr-2": {"component": 1, "H": np.eye(3).tolist()}}}
    items = pipeline.build_items(frames, lambda kind, fid: stages.get(fid), tr, {"regions": {}})
    assert [i["category"] for i in items] == ["shelving", "framed_art"]
    assert items[0]["seen_in"] == ["fr-1", "fr-2"] and items[0]["description"] == "white bookcase"
    assert items[0]["dimensions_cm"] is None                                # no valid scale: not guessed
    st = [{"id": "st-0001", "kind": "art_print", "said": "it is a print", "view_frame_id": "fr-1", "via": "voice"}]
    res = statements.apply([], st, {"fr-1", "fr-2"}, items)
    assert res[0]["status"] == "attached" and items[1]["art_status"] == "print"
    assert items[1]["claimant_statements"][0]["said"] == "it is a print"


def test_item_totals_use_range_ends_and_skip_appraisal():
    state = {"items": [{"id": "it-1", "category": "lamp", "description": "lamp", "frame_id": "fr-1"},
                       {"id": "it-2", "category": "rug", "description": "rug", "frame_id": "fr-1"},
                       {"id": "it-3", "category": "portrait", "description": "portrait", "frame_id": "fr-1"}],
             "item_valuations": {"it-1": {"status": "range", "replacement_cost": {"low": "25.00", "high": "60.00"}},
                                 "it-2": {"status": "range", "replacement_cost": {"low": "40.10", "high": "99.90"}},
                                 "it-3": {"status": "needs_appraisal", "replacement_cost": None}}}
    items = packet._items(state)
    assert [i["status"] for i in items] == ["range", "range", "needs_appraisal"]
    t = packet.compute_totals([], items)
    assert (t["items_replacement_cost_low"], t["items_replacement_cost_high"]) == ("65.10", "159.90")


def test_an_other_item_has_no_price_source_and_says_so(monkeypatch):
    monkeypatch.setattr(ip.web, "fetch", fake_fetch({}))
    r = ip.price_range({"category": "other", "description": "umbrella"}, "US")
    assert r["status"] == "no_source" and r["replacement_cost"] is None and "other" in r["reason"]


def test_the_measuring_card_and_wall_page_are_not_listed_as_items():
    """The practice run (2026-11-19) listed the university card held against the books as an item."""
    frames = [{"id": "fr-0001", "width": 1000, "height": 1000}]
    card = {"H": np.eye(3).tolist(), "corners_px": [[100, 100], [300, 100], [300, 230], [100, 230]]}
    item = lambda box, cat, desc: {"box_2d": box, "category": cat, "description": desc, "material": None,
                                   "brand_model": None, "confidence": 0.9}
    recs = {("items", "fr-0001"): {"items": [item([95, 95, 235, 305], "other", "university ID card"),
                                             item([500, 500, 900, 800], "furniture", "chair")]},
            ("card", "fr-0001"): card}
    tr = {"frames": {"fr-0001": {"component": 1, "H": np.eye(3).tolist()}}}
    out = pipeline.build_items(frames, lambda kind, fid: recs.get((kind, fid)), tr, {"regions": {}})
    assert [i["description"] for i in out] == ["chair"]


def test_id_bank_and_gift_cards_are_never_items():
    """Practice run 4: the university card was listed in a photo where its edges were not found."""
    frames = [{"id": "fr-0001", "width": 1000, "height": 1000}]
    item = lambda box, cat, desc: {"box_2d": box, "category": cat, "description": desc, "material": None,
                                   "brand_model": None, "confidence": 0.9}
    recs = {("items", "fr-0001"): {"items": [item([10, 10, 100, 160], "other", "white plastic identification card"),
                                             item([200, 200, 300, 300], "other", "gift card"),
                                             item([500, 500, 900, 800], "other", "cardboard box")]}}
    tr = {"frames": {"fr-0001": {"component": 1, "H": np.eye(3).tolist()}}}
    out = pipeline.build_items(frames, lambda kind, fid: recs.get((kind, fid)), tr, {"regions": {}})
    assert [i["description"] for i in out] == ["cardboard box"]


def test_an_item_with_a_broken_box_is_skipped_not_a_crash():
    """Recording attempt 2 (2026-11-20): an item box with 3 numbers crashed every later rebuild; three wall photos
    were marked failed and the wall was never measured."""
    frames = [{"id": "fr-0001", "width": 1000, "height": 1000}]
    item = lambda box, desc: {"box_2d": box, "category": "other", "description": desc, "material": None,
                              "brand_model": None, "confidence": 0.9}
    recs = {("items", "fr-0001"): {"items": [item([705, 786, 930], "broken"), item(None, "no box"),
                                             item([500, 500, 900, 800], "chair")]}}
    tr = {"frames": {"fr-0001": {"component": 1, "H": np.eye(3).tolist()}}}
    out = pipeline.build_items(frames, lambda kind, fid: recs.get((kind, fid)), tr, {"regions": {}})
    assert [i["description"] for i in out] == ["chair"]
