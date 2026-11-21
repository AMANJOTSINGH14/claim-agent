"""Physical-book tracking on overlapping crops of a real shelf photo (no model calls). Label: unit/fixture."""
import json
from pathlib import Path

import cv2
import pytest

from app import tracking

ROOT = Path(__file__).resolve().parents[1]
SHELF = ROOT / "tests" / "fixtures" / "images" / "commons_blyton_shelf.jpg"
READING = json.loads((ROOT / "tests" / "fixtures" / "readings" / "0b41b0bf6684776d.json").read_text(encoding="utf-8"))["reading"]
CROPS = {"fr-0001": (0, 1100), "fr-0002": (500, 1600), "fr-0003": (820, 1920)}


def crop_frames(tmp_path, spines=None, crops=CROPS, image=SHELF):
    img = cv2.imread(str(image))
    H, W = img.shape[:2]
    spines = spines if spines is not None else READING["spines"]
    frames, readings = [], {}
    for fid, (x0, x1) in crops.items():
        cv2.imwrite(str(tmp_path / f"{fid}.jpg"), img[:, x0:x1])
        frames.append({"id": fid, "width": x1 - x0, "height": H})
        rs = []
        for s in spines:
            ymin, bx0, ymax, bx1 = s["box_2d"]
            px0, px1 = bx0 / 1000 * W, bx1 / 1000 * W
            vis0, vis1 = max(px0, x0), min(px1, x1)
            if vis1 - vis0 < 0.3 * (px1 - px0):
                continue                                   # not visible enough in this photo
            box = [ymin, round((vis0 - x0) / (x1 - x0) * 1000), ymax, round((vis1 - x0) / (x1 - x0) * 1000)]
            rs.append({**s, "box_2d": box, "cut_off": vis0 > px0 or vis1 < px1})
        readings[fid] = rs
    return frames, readings


def test_whole_shelf_across_three_overlapping_photos_counts_each_book_once(tmp_path):
    frames, readings = crop_frames(tmp_path)
    sightings = sum(len(r) for r in readings.values())
    out = tracking.track(frames, readings, tmp_path, tmp_path / "align")
    assert sightings > 80                                      # many books were photographed two or three times
    assert len(out["books"]) == len(READING["spines"]) == 57
    assert {p["component"] for p in out["frames"].values()} == {1}   # all three photos aligned into one plane


def test_one_copy_in_three_photos_counts_once(tmp_path):
    frames, readings = crop_frames(tmp_path)
    out = tracking.track(frames, readings, tmp_path, tmp_path / "align")
    in_all_three = [b for b in out["books"] if len({s["frame_id"] for s in b["sightings"]}) == 3]
    assert in_all_three, "the middle of the shelf is in all three photos"
    assert all(len(b["sightings"]) == 3 for b in in_all_three)


def test_two_adjacent_copies_of_the_same_title_count_twice(tmp_path):
    # two neighbouring upright spines that read identically (e.g. two copies of one book)
    sp = [dict(s) for s in READING["spines"]]
    twins = sorted((i for i, s in enumerate(sp) if s["pose"] == "upright" and 300 < s["box_2d"][1] < 420), key=lambda i: sp[i]["box_2d"][1])[:2]
    for i in twins:
        sp[i] = {**sp[i], "visible_text": "Enid Blyton / The Same Book", "title_text": "The Same Book"}
    frames, readings = crop_frames(tmp_path, sp, {"fr-0001": (0, 1100), "fr-0002": (250, 1350)})
    out = tracking.track(frames, readings, tmp_path, tmp_path / "align")
    same = [b for b in out["books"] if "Same Book" in b["best"]["visible_text"]]
    assert len(same) == 2 and all(len(b["sightings"]) == 2 for b in same)


def test_unrelated_shelves_never_merge(tmp_path):
    frames, readings = crop_frames(tmp_path, crops={"fr-0001": (0, 1100)})
    other = cv2.imread(str(ROOT / "tests" / "fixtures" / "images" / "commons_bookshelf.jpg"))
    cv2.imwrite(str(tmp_path / "fr-0002.jpg"), other)
    frames.append({"id": "fr-0002", "width": other.shape[1], "height": other.shape[0]})
    readings["fr-0002"] = [dict(s) for s in readings["fr-0001"]]       # same boxes and text, different shelf
    out = tracking.track(frames, readings, tmp_path, tmp_path / "align")
    assert out["frames"]["fr-0002"]["component"] == 2
    assert len(out["books"]) == 2 * len(readings["fr-0001"])


@pytest.mark.parametrize("a,b,ok", [("CROSSWAY / Hughes / DISCIPLINES of a GODLY MAN", "godly man", True),
                                    ("The Hobbit", "Atomic Habits", False), ("", "anything", True)])
def test_reading_compatibility(a, b, ok):
    assert tracking.compatible(a, b) is ok


@pytest.mark.parametrize("f", [1.6, 3.0])
def test_a_closer_view_of_the_same_books_adds_no_books(tmp_path, f):
    """Stepping closer to books already photographed (the agent asks for this when spines are unreadable):
    every spine in the close photo is a book already counted. 3.0x failed (counted twice) before 2026-11-19."""
    img = cv2.imread(str(SHELF))
    H, W = img.shape[:2]
    x0, x1 = 0, 1100
    frames, readings = crop_frames(tmp_path, crops={"fr-0001": (x0, x1)})
    cw, ch = int((x1 - x0) / f), int(H / f)
    cx0, cy0 = x0 + ((x1 - x0) - cw) // 2, (H - ch) // 2
    close = cv2.resize(img[cy0:cy0 + ch, cx0:cx0 + cw], (x1 - x0, H), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(tmp_path / "fr-0002.jpg"), close)
    frames.append({"id": "fr-0002", "width": x1 - x0, "height": H})
    rs = []
    for s in READING["spines"]:
        ymin, bx0, ymax, bx1 = s["box_2d"]
        px0, px1, py0, py1 = bx0 / 1000 * W, bx1 / 1000 * W, ymin / 1000 * H, ymax / 1000 * H
        vx0, vx1, vy0, vy1 = max(px0, cx0), min(px1, cx0 + cw), max(py0, cy0), min(py1, cy0 + ch)
        if vx1 - vx0 < 0.3 * (px1 - px0) or vy1 - vy0 < 0.5 * (py1 - py0):
            continue
        box = [round((vy0 - cy0) / ch * 1000), round((vx0 - cx0) / cw * 1000),
               round((vy1 - cy0) / ch * 1000), round((vx1 - cx0) / cw * 1000)]
        rs.append({**s, "box_2d": box, "cut_off": (vx0, vx1, vy0, vy1) != (px0, px1, py0, py1)})
    readings["fr-0002"] = rs
    out = tracking.track(frames, readings, tmp_path, tmp_path / "align")
    assert len(rs) >= 5, "the close view shows several spines"
    assert {p["component"] for p in out["frames"].values()} == {1}       # the close photo joins the far one
    assert len(out["books"]) == len(readings["fr-0001"])


def test_a_spine_cut_off_by_the_photo_edge_is_not_a_second_book():
    """Books-only practice run (2026-11-20): "ROSSWAY / G" at the left edge of the first photo became a ninth book."""
    placement = {"fr-1": {"width": 1000, "height": 2000}, "fr-2": {"width": 1000, "height": 2000}}
    frag = {"frame_id": "fr-1", "box_px": [0, 100, 60, 1900], "box_plane": [0, 100, 60, 1900],
            "visible_text": "ROSSWAY / G", "legibility": "partial"}
    whole = {"frame_id": "fr-2", "box_px": [300, 80, 420, 1950], "box_plane": [-40, 80, 80, 1950],
             "visible_text": "CROSSWAY / DISCIPLINES of a GODLY MAN", "legibility": "legible"}
    other = {"frame_id": "fr-1", "box_px": [60, 100, 160, 1900], "box_plane": [60, 100, 160, 1900],
             "visible_text": "ANOTHER BOOK", "legibility": "legible"}
    books = [{"id": "pb-0001", "component": 1, "sightings": [frag], "best": frag},
             {"id": "pb-0002", "component": 1, "sightings": [other], "best": other},
             {"id": "pb-0003", "component": 1, "sightings": [whole], "best": whole}]
    tracking._merge_edge_fragments(books, placement)
    assert [b["id"] for b in books] == ["pb-0002", "pb-0003"] and len(books[1]["sightings"]) == 2
    assert books[1]["sightings"][-1]["fragment"] and not whole.get("fragment")
    # a legible spine, one not inside the other book's outline, or text that is not part of its reading: kept separate
    for change in ({"legibility": "legible"}, {"box_plane": [0, 100, 300, 1900]}, {"visible_text": "ZEBRA / Q"}):
        s = {**frag, **change}
        books = [{"id": "pb-0001", "component": 1, "sightings": [s], "best": s},
                 {"id": "pb-0003", "component": 1, "sightings": [whole], "best": whole}]
        tracking._merge_edge_fragments(books, placement)
        assert len(books) == 2


def test_a_spine_split_into_two_pieces_is_still_one_book():
    """Books-only practice run 2 (2026-11-20): a cut-off piece in one photo and a stray "R. KENT" box beside the same
    spine in a later photo were tracked as a ninth book."""
    whole = {"frame_id": "fr-6", "box_px": [300, 80, 420, 1950], "box_plane": [-40, 0, 480, 2050],
             "visible_text": "CROSSWAY / R. KENT HUGHES / DISCIPLINES of a GODLY MAN", "legibility": "legible"}
    piece1 = {"frame_id": "fr-1", "box_px": [0, 0, 440, 2040], "box_plane": [0, 0, 440, 2040],
              "visible_text": "GODLY MAN / R. Kent Hughes / CROSSWAY", "legibility": "partial"}
    piece2 = {"frame_id": "fr-9", "box_px": [430, 300, 470, 1900], "box_plane": [-20, 40, 460, 2040],
              "visible_text": "R. KENT", "legibility": "partial"}
    books = [{"id": "pb-0002", "component": 1, "sightings": [piece1, piece2], "best": piece1},
             {"id": "pb-0009", "component": 1, "sightings": [whole], "best": whole}]
    tracking._merge_edge_fragments(books, {})
    assert [b["id"] for b in books] == ["pb-0009"] and len(books[0]["sightings"]) == 3
    assert books[0]["best"] is whole                                    # a piece never names or measures the book


def test_a_whole_spine_is_not_a_new_book_when_its_piece_took_the_books_place_in_that_photo():
    """Books-only practice run 2 replay: in the last photo the "R. KENT" piece was matched to the book, so the whole
    spine in that photo became a tenth book. It joins the book; the piece is marked as a fragment."""
    earlier = {"frame_id": "fr-6", "box_px": [0, 0, 1, 1], "box_plane": [-100, -300, 2220, 470],
               "visible_text": "CROSSWAY / Hughes / DISCIPLINES of a GODLY MAN", "legibility": "legible"}
    piece = {"frame_id": "fr-9", "box_px": [0, 0, 1, 1], "box_plane": [-26, 46, 2040, 468],
             "visible_text": "R. KENT", "legibility": "partial"}
    whole = {"frame_id": "fr-9", "box_px": [0, 0, 1, 1], "box_plane": [-96, -300, 2200, 250],
             "visible_text": "CROSSWAY / Hughes / DISCIPLINES of a GODLY MAN", "legibility": "legible"}
    books = [{"id": "pb-0009", "component": 1, "sightings": [earlier, piece], "best": earlier},
             {"id": "pb-0010", "component": 1, "sightings": [whole], "best": whole}]
    tracking._merge_edge_fragments(books, {})
    assert [b["id"] for b in books] == ["pb-0009"]
    assert [x.get("fragment", False) for x in books[0]["sightings"]] == [False, True, False]
    # the other book's piece in that photo is legible: two different books, kept apart
    books = [{"id": "pb-0009", "component": 1, "sightings": [earlier, {**piece, "legibility": "legible"}], "best": earlier},
             {"id": "pb-0010", "component": 1, "sightings": [whole], "best": whole}]
    tracking._merge_edge_fragments(books, {})
    assert len(books) == 2
