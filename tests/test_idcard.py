"""A plain bank-card-size card (e.g. the back of a university ID card) as the scale reference: the model's rough
corner points are snapped to the card's edges, and the card's standard size gives millimetres.
Label: synthetic (a drawn card on an openly licensed shelf photo, or on a synthetic shelf with known sizes);
the model is replaced by points with deliberate error. Not real accuracy."""
import json

import cv2
import numpy as np
import pytest

from app import measure, pipeline, tracking
from app.vision import corners, scale
from tests import synthetic_shelf as syn
from tests.test_tracking import ROOT

SHELF = cv2.imread(str(ROOT / "tests" / "fixtures" / "images" / "commons_bookshelf.jpg"))
CARD_W, CARD_H = scale.ID_CARD_MM


def composite(quad, finger=True):
    ph = syn.put_id_card(SHELF, quad, finger=finger)
    ph = cv2.imdecode(cv2.imencode(".jpg", ph, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR)
    return cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY)


def size_error(d, quad, landscape=True) -> float:
    """Largest error, in mm on the card, of the true outline's corners measured through the found scale."""
    w, h = (CARD_W, CARD_H) if landscape else (CARD_H, CARD_W)
    got = cv2.perspectiveTransform(np.float32(quad).reshape(-1, 1, 2), np.array(d["H"])).reshape(-1, 2)
    return float(np.max(np.linalg.norm(got - np.float32([(0, 0), (w, 0), (w, h), (0, h)]), axis=1)))


@pytest.mark.parametrize("quad, landscape", [
    ([(1300, 700), (1640, 690), (1648, 905), (1306, 912)], True),          # card against darker spines
    ([(600, 250), (790, 250), (790, 550), (600, 550)], False),             # held upright
])
def test_rough_model_corners_are_snapped_to_the_card_edges(quad, landscape):
    gray = composite(quad)
    q = np.float32(quad)
    rng = np.random.default_rng(1)
    errs, withheld = [], 0
    for _ in range(10):                                   # pointing error up to 4% of the card's size
        d = scale.id_card_from_points(gray, q + rng.uniform(-0.04, 0.04, q.shape) * np.linalg.norm(q[2] - q[0]))
        if not d.get("H"):
            withheld += 1                                 # an unclear outline is withheld, never guessed
            continue
        errs.append(size_error(d, quad, landscape))
    assert withheld <= 2 and max(errs) < 1.0              # under 1 mm anywhere on an 85.6 mm card


def test_pointed_corners_that_are_not_card_shaped_are_refused():
    gray = composite([(1300, 700), (1640, 690), (1648, 905), (1306, 912)])
    d = scale.id_card_from_points(gray, [(1300, 600), (1640, 600), (1640, 940), (1300, 940)])   # a square
    assert "H" not in d and "shape" in d["reason"]


def test_a_card_on_the_shelf_plane_measures_the_books(tmp_path):
    """Synthetic shelf with known sizes; the card's located corners go through the normal measurement path."""
    plane = syn.plane_canvas()
    truth = plane[1]
    H = syn.camera(0.0)
    img, _ = syn.photo(H, plane=plane, card="id")
    cv2.imwrite(str(tmp_path / "fr-0001.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    q = syn.id_card_quad(H)
    pts = q + np.random.default_rng(2).uniform(-0.03, 0.03, q.shape) * np.linalg.norm(q[2] - q[0])
    card = scale.id_card_from_points(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pts)
    assert card.get("H"), card
    stages = tmp_path / "stages"
    (stages / "card").mkdir(parents=True)
    (stages / "card" / "fr-0001.json").write_text(json.dumps(card), encoding="utf-8")
    frames = [{"id": "fr-0001", "width": img.shape[1], "height": img.shape[0]}]
    tr = tracking.track(frames, {"fr-0001": syn.readings(H, truth)}, tmp_path, tmp_path / "align")
    res = measure.measure_regions(tr, {}, tmp_path, stages / "scale", None)
    reg = res["regions"][1]
    assert reg["valid"] and reg["reference_kind"] == "id_card" and "ISO/IEC 7810" in reg["scale_basis"]
    errs = []
    for b in tr["books"]:
        if b["id"] not in res["books"]:            # withheld only when the card covers part of that spine's end
            assert measure._card_hides_end(b["best"]["box_px"], card) and b["id"] in reg["withheld_books"]
            continue
        m = res["books"][b["id"]]
        t = truth[int(b["best"]["visible_text"].split()[1])]
        errs.append(abs(m["spine_height_cm"] * 10 - t["h_mm"]) / t["h_mm"])
    assert np.median(errs) < 0.03 and "bank-card-size card" in next(iter(res["books"].values()))["basis"]
    longer = measure.measure_regions(tr, {}, tmp_path, stages / "scale", None, card_long_mm=CARD_W * 1.05)
    k = next(iter(res["books"]))
    assert longer["books"][k]["spine_height_cm"] == pytest.approx(res["books"][k]["spine_height_cm"] * 1.05, abs=0.15)


def test_card_stage_uses_the_model_points_and_withholds_without_a_card(tmp_path, monkeypatch):
    quad = [(1300, 700), (1640, 690), (1648, 905), (1306, 912)]
    ph = syn.put_id_card(SHELF, quad)
    path = tmp_path / "frames" / "fr-0001.jpg"
    path.parent.mkdir()
    cv2.imwrite(str(path), ph, [cv2.IMWRITE_JPEG_QUALITY, 92])
    h, w = ph.shape[:2]
    pts = [{"label": k, "point": [round((y + 6) / h * 1000), round((x - 5) / w * 1000)]}
           for k, (x, y) in zip(corners.LABELS["id_card"], quad)]
    answers = {"fr-0001": {"visible": True, "points": pts, "notes": "", "model": "fake", "cache": "fresh"},
               "fr-0002": {"visible": False, "points": [], "notes": "no card", "model": "fake", "cache": "fresh"}}
    calls = []
    monkeypatch.setattr(corners, "locate", lambda data, kind, **k: calls.append(kind) or answers[current[0]])
    stages = tmp_path / "stages"
    current = ["fr-0001"]
    rec = pipeline.card_stage(stages, path, "fr-0001", "live")
    assert rec.get("H") and rec["kind"] == "id_card" and calls == ["id_card"]
    assert measure.card_in_photo(stages / "scale", tmp_path / "frames", "fr-0001")["kind"] == "id_card"
    assert pipeline.card_stage(stages, path, "fr-0001", "live") == rec and calls == ["id_card"]     # saved, no new call
    current[0] = "fr-0002"
    cv2.imwrite(str(tmp_path / "frames" / "fr-0002.jpg"), SHELF)
    rec2 = pipeline.card_stage(stages, tmp_path / "frames" / "fr-0002.jpg", "fr-0002", "live")
    assert "H" not in rec2 and "no bank-card-size card" in rec2["reason"]
    assert measure.card_in_photo(stages / "scale", tmp_path / "frames", "fr-0002") is None
