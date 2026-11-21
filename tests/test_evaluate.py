"""Scoring against ground truth (Step 7.2). Label: fixture (synthetic packet and truth written by the test)."""
import csv
import json

from app import evaluate

TRUTH = ["Atomic Habits", "The Hobbit", "Dune", "Educated", "Sapiens"]


def write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def truth_dir(tmp_path):
    d = tmp_path / "gt"
    d.mkdir()
    write(d / "books.csv", ["unit", "shelf", "position", "spine_title", "spine_author", "legible", "orientation", "notes"],
          [["U1", "S1", i + 1, t, "", "yes", "upright", ""] for i, t in enumerate(TRUTH)])
    write(d / "spines.csv", ["unit", "shelf", "position", "title", "height_mm", "thickness_mm"],
          [["U1", "S1", 1, TRUTH[0], 240, 30], ["U1", "S1", 2, TRUTH[1], 200, 25]])
    write(d / "prices.csv", ["unit", "shelf", "position", "title", "market", "new_amount", "new_currency", "new_url", "new_date",
                             "new_source_type", "used_amount", "used_currency", "used_url", "used_date", "used_condition", "notes"],
          [["U1", "S1", 1, TRUTH[0], "GB", "10.00", "GBP", "https://x", "2026-11-19", "retail", "", "", "", "", "", ""]])
    write(d / "items.csv", ["item", "category", "description", "brand_model", "notes"],
          [["1", "lamp", "desk lamp", "", ""], ["2", "furniture", "office chair", "", ""]])
    write(d / "room.csv", ["key", "value", "notes"],
          [["floor_length_m", "4", ""], ["floor_width_m", "3", ""], ["ceiling_height_m", "2.5", ""]])
    return d


def book(i, title, status="identified", **kw):
    return {"id": f"pb-{i:04d}", "shelf": "region-1/row-1", "position": i, "status": status, "title": title,
            "observed": {"visible_text": title or "", "title_text": title}, **kw}


def packet(titles, **kw):
    return {"books": [book(i + 1, t) for i, t in enumerate(titles)], "items": kw.get("items", []),
            "room": kw.get("room", {}), "timing": {"finish_to_packet_s": kw.get("fp", 42.0)}}


def by_name(res, prefix):
    return next(m for m in res["metrics"] if m["metric"].startswith(prefix))


def test_perfect_prediction_passes_count_and_identification(tmp_path):
    res = evaluate.score(packet(TRUTH), truth_dir(tmp_path))
    assert by_name(res, "1.")["pass"] and by_name(res, "1.")["observed"] == 0
    m2 = by_name(res, "2.")
    assert m2["numerator"] == 5 and m2["denominator"] == 5 and m2["pass"]
    assert by_name(res, "8.")["pass"]


def test_marketplace_quote_cannot_pass_against_equal_retail_price(tmp_path):
    p = packet(TRUTH)
    p["books"][0]["replacement_cost"] = {"amount": "10.00", "currency": "GBP", "source": "eBay"}
    row = by_name(evaluate.score(p, truth_dir(tmp_path)), "4.")["rows"][0]
    assert row["source_type_mismatch"] and not row["pass"] and not row["missing_quote"]


def test_swapping_two_adjacent_titles_scores_both_wrong(tmp_path):
    swapped = [TRUTH[0], TRUTH[2], TRUTH[1], TRUTH[3], TRUTH[4]]
    m2 = by_name(evaluate.score(packet(swapped), truth_dir(tmp_path)), "2.")
    assert m2["numerator"] == 3
    assert m2["observed"]["confidently_wrong_count"] == 2
    assert not m2["pass"]


def test_missing_book_is_a_gap_not_a_shift(tmp_path):
    res = evaluate.score(packet([TRUTH[0], TRUTH[1], TRUTH[3], TRUTH[4]]), truth_dir(tmp_path))
    m2 = by_name(res, "2.")
    assert m2["numerator"] == 4 and m2["observed"]["confidently_wrong_count"] == 0
    assert by_name(res, "1.")["observed"] == 0.2 and not by_name(res, "1.")["pass"]


def test_unidentified_is_not_confidently_wrong(tmp_path):
    p = packet(TRUTH)
    p["books"][1].update(status="unidentified", title=None)
    m2 = by_name(evaluate.score(p, truth_dir(tmp_path)), "2.")
    assert m2["numerator"] == 4 and m2["observed"]["confidently_wrong_count"] == 0


def test_dimensions_prices_items_room(tmp_path):
    p = packet(TRUTH, items=[{"id": "it-1", "category": "lamp", "description": "table lamp"},
                             {"id": "it-2", "category": "electronics", "description": "office chair"}],
               room={"floor_area_m2": 12.6, "wall_area_m2": 30.0})
    p["books"][0].update(spine_height_cm=25.0, spine_thickness_cm=3.3, replacement_cost={"amount": "11.99", "currency": "GBP"})
    p["books"][1].update(spine_height_cm=20.0, spine_thickness_cm=4.0)
    res = evaluate.score(p, truth_dir(tmp_path))
    m3 = by_name(res, "3.")
    assert (m3["numerator"], m3["denominator"]) == (1, 2)            # 25 mm off on thickness for the second book
    assert by_name(res, "4.")["numerator"] == 1                       # 11.99 vs 10.00 = 19.9%
    m5 = by_name(res, "5.")
    assert (m5["numerator"], m5["denominator"]) == (1, 2)            # chair found but as the wrong category
    assert by_name(res, "6.")["pass"] and by_name(res, "6.")["observed"] == 0.05
    assert by_name(res, "7.")["pass"]                                 # 35 m2 true, 30 predicted = 14.3%


def test_withheld_room_fails_with_reason(tmp_path):
    res = evaluate.score(packet(TRUTH, room={"withheld": ["floor area: fewer than two walls measured"]}), truth_dir(tmp_path))
    m6 = by_name(res, "6.")
    assert not m6["pass"] and "fewer than two walls" in m6["note"]


def test_cli_writes_results(tmp_path):
    pk = tmp_path / "claim_packet.json"
    pk.write_text(json.dumps(packet(TRUTH)), encoding="utf-8")
    evaluate.main(["sw-test", "--truth", str(truth_dir(tmp_path)), "--packet", str(pk), "--label", "unit", "--out", str(tmp_path / "res")])
    out = tmp_path / "res" / "sw-test_unit"
    assert json.loads((out / "results.json").read_text(encoding="utf-8"))["sample_sizes"]["books"] == 5
    assert "| 2. identification" in (out / "results.md").read_text(encoding="utf-8")


def test_runtime_never_reads_ground_truth():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "app"
    offenders = [str(p) for p in root.rglob("*.py") if p.name != "evaluate.py"
                 and any(w in p.read_text(encoding="utf-8") for w in ("ground_truth", "private/", "app.evaluate", "from . import evaluate"))]
    assert offenders == []


def test_metrics_without_ground_truth_are_not_failed(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    res = evaluate.score(packet(TRUTH), d)
    assert [m["pass"] for m in res["metrics"][:7]] == [None] * 7
    assert "no ground truth" in evaluate.to_markdown({**res, "sweep_id": "x", "label": "y", "scored_at": "z"})


def test_items_outside_the_named_categories_are_scored_as_other(tmp_path):
    """The brief asks for everything that is not a book; an umbrella or toiletries are listed as "other", scored like
    any item, and do not raise a truth warning."""
    d = truth_dir(tmp_path)
    write(d / "items.csv", ["item", "category", "description", "brand_model", "notes"],
          [["1", "lamp", "desk lamp", "", ""], ["2", "other", "umbrella", "", ""], ["3", "other", "body wash bottle", "", ""]])
    p = packet(TRUTH, items=[{"id": "it-1", "category": "lamp", "description": "desk lamp"},
                             {"id": "it-2", "category": "other", "description": "folded umbrella"}])
    res = evaluate.score(p, d)
    m5 = by_name(res, "5.")
    assert (m5["numerator"], m5["denominator"]) == (2, 3)            # the body wash was missed and counts against
    assert not res["truth_warnings"]


def test_other_items_are_paired_by_description_not_by_the_catch_all_category(tmp_path):
    """Practice run 2 (2026-11-19): every truth item in 'other' was paired with whatever 'other' item was left
    (body wash with a wallet), inflating metric 5. A shared category alone may pair only specific categories."""
    d = truth_dir(tmp_path)
    write(d / "items.csv", ["item", "category", "description", "brand_model", "notes"],
          [["1", "other", "body wash", "", ""], ["2", "other", "umbrella", "", ""], ["3", "other", "wallet (closed)", "", ""],
           ["4", "furniture", "chair", "", ""], ["5", "electronics", "phone", "", ""]])
    p = packet(TRUTH, items=[{"id": "it-1", "category": "other", "description": "brown leather wallet"},
                             {"id": "it-2", "category": "other", "description": "bottle of body wash"},
                             {"id": "it-3", "category": "other", "description": "orange detergent bottle"},
                             {"id": "it-4", "category": "furniture", "description": "black folding chair"},
                             {"id": "it-5", "category": "electronics", "description": "smartphone"}])
    rows = {r["truth"]: r for r in by_name(evaluate.score(p, d), "5.")["rows"]}
    assert rows["body wash"]["predicted"] == "it-2" and rows["wallet (closed)"]["predicted"] == "it-1"
    assert rows["umbrella"]["predicted"] is None and rows["umbrella"]["unmatched_same_category"] == ["orange detergent bottle"]
    assert rows["chair"]["predicted"] == "it-4" and rows["phone"]["predicted"] == "it-5"
    assert by_name(evaluate.score(p, d), "5.")["numerator"] == 4


def test_titles_match_without_subtitles_or_bracketed_notes():
    """Practice run 3: the app's correct "With" was scored confidently wrong against "With: Reimagining the Way ..."."""
    assert evaluate.same_title("With", "With: Reimagining the Way You Relate to God")
    assert evaluate.same_title("Mark", "Mark (Crossway)")
    assert not evaluate.same_title("With", "Without Fear")
    assert not evaluate.same_title("Mark", "Matthew (Crossway)")


def test_an_item_is_what_it_is_not_what_it_is_in(tmp_path):
    """Practice run 3: "headset in its box" was paired with a "blue box" because both say "box"."""
    d = truth_dir(tmp_path)
    write(d / "items.csv", ["item", "category", "description", "brand_model", "notes"],
          [["1", "electronics", "headset in its box", "", ""], ["2", "lamp", "lamp (standing on the chair)", "", ""]])
    p = packet(TRUTH, items=[{"id": "it-1", "category": "other", "description": "blue box"},
                             {"id": "it-2", "category": "electronics", "description": "black over-ear headphones"},
                             {"id": "it-3", "category": "lamp", "description": "cylindrical desk lamp"}])
    rows = {r["truth"]: r for r in by_name(evaluate.score(p, d), "5.")["rows"]}
    assert rows["headset in its box"]["predicted"] == "it-2" and rows["headset in its box"]["pass"]
    assert rows["lamp (standing on the chair)"]["predicted"] == "it-3"


def test_ceiling_height_is_reported_beside_the_pass_bars(tmp_path):
    res = evaluate.score(packet(TRUTH, room={"height_m": 2.45}), truth_dir(tmp_path))
    assert res["extras"]["ceiling_height"] == {"truth_m": 2.5, "predicted_m": 2.45, "rel_error": 0.02, "note": None}
    md = evaluate.to_markdown({"sweep_id": "sw-x", "label": "test", "scored_at": "now", "sample_sizes": {}, **res})
    assert "ceiling height 2.45 m vs tape 2.5 m, error 2.0%" in md


def test_wall_area_of_the_walls_shown_when_no_floor_is_measured(tmp_path):
    """The operator keeps wall area but not floor: metric 7 compares the walls shown (tape width x ceiling height)."""
    d = truth_dir(tmp_path)
    write(d / "room.csv", ["key", "value", "notes"],
          [["ceiling_height_m", "2.27", ""], ["walls_shown_width_m", "1.20", ""]])
    res = evaluate.score(packet(TRUTH, room={"walls_shown_area_m2": 2.60, "height_m": 2.24}), d)
    m7 = by_name(res, "7.")
    assert "walls shown only" in m7["metric"] and m7["denominator"] == 2.724 and m7["pass"]      # 4.6% off
    assert by_name(res, "6.")["pass"] is None                                                       # no floor truth


def test_a_row_listed_right_to_left_is_paired_in_reverse():
    """Practice run (2026-11-20): with the phone turned the other way the app listed the shelf right to left."""
    truth = [{"spine_title": t} for t in ("Alpha Book", "Bravo Book", "Charlie Book", "Delta Book")]
    pred = [{"observed": {"visible_text": t}, "identification": {"title": t}, "status": "identified"}
            for t in ("Delta Book", "Charlie Book", "Bravo Book", "Alpha Book")]
    assert evaluate.align(pred[::-1], truth)[0] > evaluate.align(pred, truth)[0]


def test_a_short_word_inside_a_longer_one_is_not_a_match():
    """Official run (2026-11-20): 'face wash' was scored as found because 'face' is inside 'surface'."""
    assert evaluate.item_similarity("face wash", "white surface") == 0
    assert evaluate.item_similarity("phone", "smartphone") == 1
