"""Scale card + measurement on SYNTHETIC shelves with known sizes (label: synthetic; not real accuracy)."""
import cv2
import numpy as np
import pytest

from app import measure, tracking
from tests import synthetic_shelf as syn


def test_long_spine_boundaries_are_visible_in_multiple_photos(tmp_path):
    gray = np.full((90, 220), 125, np.uint8)
    gray[32:55, 10:210] = 45
    gray[40:45, 30:185:5] = 190
    sight = {"box_px": [10, 24, 210, 64]}
    images = {"a": gray, "b": gray.copy()}
    book = {"sightings": [{"frame_id": fid, **sight} for fid in images]}
    transforms = {fid: np.eye(3) for fid in images}
    def measured():
        return measure._repeat_thickness(book, "horizontal", {}, np.eye(3), transforms, tmp_path, images, 1)
    cm, fids = measured()
    assert abs(cm - 2.3) <= .3 and fids == ["a", "b"]
    images["b"][:] = 125
    assert measured() is None


def run(tmp_path, views, square_mm=None, refine=True, crop_left_px=0):
    plane = syn.plane_canvas()
    truth = plane[1]
    frames, readings = [], {}
    for k, (Hcam, off) in enumerate(views, 1):
        img, _ = syn.photo(Hcam, off, plane=plane)
        if crop_left_px:
            img = img.copy(); img[:, :crop_left_px] = 30
        fid = f"fr-{k:04d}"
        cv2.imwrite(str(tmp_path / f"{fid}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames.append({"id": fid, "width": img.shape[1], "height": img.shape[0]})
        readings[fid] = syn.readings(Hcam, truth, seed=k)
    excl = measure.card_exclusions([f["id"] for f in frames], tmp_path, tmp_path / "scale")
    tr = tracking.track(frames, readings, tmp_path, tmp_path / "align", exclude=excl)
    res = measure.measure_regions(tr, {b["id"]: "upright" for b in tr["books"]}, tmp_path, tmp_path / "scale", square_mm, refine=refine)
    errs = []
    for b in tr["books"]:
        m = res["books"].get(b["id"])
        if m:
            t = truth[int(b["best"]["visible_text"].split()[1])]
            errs.append((abs(m["spine_height_cm"] * 10 - t["h_mm"]) / t["h_mm"], abs(m["spine_thickness_cm"] * 10 - t["w_mm"]) / t["w_mm"]))
    return res, np.array(errs), len(truth), len(tr["books"])


def test_front_view_measures_heights_and_thicknesses(tmp_path):
    res, errs, n_truth, n_books = run(tmp_path, [(syn.camera(0.0), (0, 0))])
    reg = res["regions"][1]
    assert reg["valid"] and n_books == n_truth and len(errs) == n_truth
    assert np.median(errs[:, 0]) < 0.03 and np.median(errs[:, 1]) < 0.08
    assert (np.max(errs, axis=1) <= 0.15).mean() >= 0.85                 # metric 3 style: both within 15%


def test_oblique_view_still_measures(tmp_path):
    res, errs, n, _ = run(tmp_path, [(syn.camera(0.30), (0, 0))])
    assert res["regions"][1]["valid"] and np.median(errs[:, 0]) < 0.06


def test_partly_visible_card(tmp_path):
    res, errs, n, _ = run(tmp_path, [(syn.camera(0.0), (0, 0))], crop_left_px=150)
    assert res["regions"][1]["valid"] and np.median(errs[:, 0]) < 0.03


def test_card_held_off_the_shelf_plane_is_withheld(tmp_path):
    res, errs, _, _ = run(tmp_path, [(syn.camera(0.05), (0, 0)), (syn.camera(0.10, shift_px=-260), (25, 0))])
    reg = res["regions"][1]
    assert not reg["valid"] and "shelf plane" in reg["reason"] and len(errs) == 0


def test_measured_card_size_scales_results(tmp_path):
    a, _, _, _ = run(tmp_path, [(syn.camera(0.0), (0, 0))])
    b, _, _, _ = run(tmp_path, [(syn.camera(0.0), (0, 0))], square_mm=27.0)        # printer shrank the card by 10%
    k = next(iter(a["books"]))
    assert b["books"][k]["spine_height_cm"] == pytest.approx(a["books"][k]["spine_height_cm"] * 0.9, abs=0.15)
    assert "measured by the claimant: 27.0 mm" in b["books"][k]["scale_basis"]


def test_edge_refinement_is_not_worse_for_thickness(tmp_path):
    _, plain, _, _ = run(tmp_path, [(syn.camera(0.0), (0, 0))], refine=False)
    _, refined, _, _ = run(tmp_path, [(syn.camera(0.0), (0, 0))], refine=True)
    assert np.median(refined[:, 1]) <= np.median(plain[:, 1]) + 0.005


def test_region_without_a_card_is_withheld_not_guessed(tmp_path):
    canvas, truth = syn.plane_canvas()
    H = syn.camera(0.0)
    img = cv2.warpPerspective(canvas, H, (1600, 900))
    cv2.imwrite(str(tmp_path / "fr-0001.jpg"), img)
    tr = tracking.track([{"id": "fr-0001", "width": 1600, "height": 900}], {"fr-0001": syn.readings(H, truth)}, tmp_path, tmp_path / "align")
    res = measure.measure_regions(tr, {}, tmp_path, tmp_path / "scale", None)
    assert res["books"] == {} and res["regions"][1]["reason"] == "no scale card seen in this region"


@pytest.mark.parametrize("visible", [True, False])
def test_tilted_horizontal_spine_thickness(tmp_path, monkeypatch, visible):
    # Synthetic shelf with an already calibrated plane (1 pixel per mm). The
    # enclosing rectangle includes the slant as well as the spine thickness.
    img = np.full((180, 300), 32, np.uint8)
    if visible:
        cv2.fillConvexPoly(img, np.int32([(30, 75), (230, 55), (230, 75), (30, 95)]), 205)
    cv2.imwrite(str(tmp_path / "view.jpg"), img)
    sighting = {"frame_id": "view", "box_px": [30, 55, 230, 95], "box_plane": [30, 55, 230, 95]}
    track = {"frames": {"view": {"component": 1, "H": np.eye(3)}},
             "books": [{"id": "copy", "component": 1, "best": sighting}]}
    monkeypatch.setattr(measure, "card_in_photo", lambda *args: {"H": np.eye(3), "corners": 12, "reproj_mm": 0})
    m = measure.measure_regions(track, {"copy": "horizontal"}, tmp_path, tmp_path, None)["books"]["copy"]
    assert m["spine_height_cm"] == 20
    assert m["spine_thickness_cm"] == pytest.approx(2 if visible else 4, abs=0.15)
    assert m["edge_refined"] is visible


def test_a_book_is_measured_where_the_card_does_not_cover_it():
    """Practice run 4: lying books whose ends the card hid came out 22-31% short. Another sighting of the same book
    that the card does not cover is used instead."""
    card = {"corners_px": [[0, 40], [100, 40], [100, 100], [0, 100]]}
    covered = {"frame_id": "a", "box_px": [50, 50, 300, 80]}
    clear = {"frame_id": "b", "box_px": [40, 50, 300, 80]}
    book = {"best": covered, "sightings": [covered, clear]}
    assert measure._measuring_sighting(book, {"a": card}, {"a", "b"}) is clear
    assert measure._measuring_sighting({"best": clear, "sightings": [clear]}, {"a": card}, {"a", "b"}) is clear
    assert measure._measuring_sighting({"best": covered, "sightings": [covered]}, {"a": card}, {"a"}) is covered


def test_books_in_a_pile_do_not_overlap():
    """Practice runs 4 and 6: the model's boxes for a tight pile overlap, so thicknesses came out too big. The boundary
    goes to the edge where the books touch; a neighbour box that covers most of a book is ignored (it is the wrong one)."""
    gray = np.full((300, 400), 120, np.uint8)
    gray[100:140, 10:300] = 210                      # book A, lying, rows 100-140
    gray[140:180, 10:300] = 50                       # book B under it, rows 140-180
    a = {"id": "a", "sightings": [{"frame_id": "f", "box_px": [10, 100, 300, 152]}]}
    b = {"id": "b", "sightings": [{"frame_id": "f", "box_px": [10, 132, 300, 180]}]}
    poses = {"a": "horizontal", "b": "horizontal"}
    top = measure._clamp_in_stack([10, 100, 300, 152], a, "f", [a, b], poses, gray)
    assert abs(top[3] - 140) <= 2                    # A's bottom moved to the real boundary, not B's box top
    low = measure._clamp_in_stack([10, 132, 300, 180], b, "f", [a, b], poses, gray)
    assert abs(low[1] - 140) <= 2
    big = {"id": "c", "sightings": [{"frame_id": "f", "box_px": [10, 60, 300, 175]}]}
    thin = measure._clamp_in_stack([10, 160, 300, 180], b, "f", [big, b], {"c": "horizontal", "b": "horizontal"}, gray)
    assert thin == [10, 160, 300, 180]               # c covers most of b: c's box is wrong, b keeps its own


def test_metric_view_avoids_clipping_and_card_at_spine_end():
    card = {"corners_px": [[0, 20], [51, 20], [51, 80], [0, 80]]}
    truncated = {"frame_id": "card", "box_px": [52, 40, 280, 60]}
    clipped = {"frame_id": "close", "box_px": [0, 90, 290, 112]}
    complete = {"frame_id": "clear", "box_px": [20, 40, 280, 60]}
    sightings = [truncated, clipped, complete]
    shapes = {s["frame_id"]: (150, 300) for s in sightings}
    assert measure._card_hides_end(truncated["box_px"], card)
    assert measure._measuring_sighting({"best": truncated, "sightings": sightings}, {"card": card},
                                       set(shapes), shapes) == complete
