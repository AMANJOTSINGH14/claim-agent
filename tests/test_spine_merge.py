"""Pure-logic tests for tile merging (no model calls). Label: unit."""
from app.vision.spines import ShelfReading, Spine, merge_tiles, same_book, to_pixels


def spine(box, pose="upright", text="", cut=False):
    return Spine(box_2d=box, pose=pose, legibility="legible" if text else "illegible", visible_text=text,
                 title_text=None, author_text=None, publisher_text=None, edition_cues=[], cut_off=cut, confidence=0.9)


def test_to_pixels_uses_ymin_xmin_ymax_xmax_order():
    assert to_pixels([100, 200, 500, 300], 1000, 2000) == (200, 200, 300, 1000)


def test_horizontal_book_over_uprights_does_not_swallow_them():
    # Regression (2026-11-19): a wide horizontal box touching the tops of upright spines removed them.
    flat = [300, 100, 400, 900]
    upright = [390, 120, 950, 160]
    assert not same_book(flat, upright)


def test_partial_copy_in_neighbour_tile_is_dropped_and_complete_copy_kept():
    # Image 1000 px wide; tiles [0, 600] and [400, 1000]. The book spans x 450-560 (full image).
    left = ShelfReading(spines=[spine([100, 750, 900, 933], text="FULL")], notes="")        # 450-560 in tile 0
    right = ShelfReading(spines=[spine([100, 83, 900, 200], text="PART", cut=True)], notes="")  # ~450-520 in tile 1
    merged = merge_tiles([((0, 600), left), ((400, 1000), right)], width=1000)
    assert [s.visible_text for s in merged.spines] == ["FULL"]


def test_two_adjacent_books_in_same_tile_are_both_kept():
    tile = ShelfReading(spines=[spine([100, 100, 900, 150], text="A"), spine([100, 145, 900, 195], text="A")], notes="")
    merged = merge_tiles([((0, 1000), tile)], width=1000)
    assert len(merged.spines) == 2


def test_merge_orders_left_to_right():
    tile = ShelfReading(spines=[spine([100, 600, 900, 650], text="R"), spine([100, 100, 900, 150], text="L")], notes="")
    assert [s.visible_text for s in merge_tiles([((0, 1000), tile)], 1000).spines] == ["L", "R"]
