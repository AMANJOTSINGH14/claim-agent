"""Which stills are read (Step 7.2 throughput). Label: fixture (crops of a CC photo at known offsets); the
model stages are replaced by a recorder, so no requests are made."""
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import main, store
from tests import synthetic_shelf

IMG = cv2.imread(str(Path(__file__).parent / "fixtures" / "images" / "commons_bookshelf.jpg"))
W = 800


def crop(x, card=False):
    c = IMG[:, x:x + W].copy()
    if card:
        k = synthetic_shelf.card_image()
        k = cv2.resize(k, (300, int(300 * k.shape[0] / k.shape[1])))
        c[40:40 + k.shape[0], 40:340] = k if k.ndim == 3 else cv2.cvtColor(k, cv2.COLOR_GRAY2BGR)
    return cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def closer(x, f):
    """The middle of crop(x) seen f times closer, at the same output size (the user stepped in)."""
    c = IMG[:, x:x + W]
    h, w = c.shape[:2]
    ch, cw = int(h / f), int(w / f)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    z = cv2.resize(c[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.imencode(".jpg", z, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    read = []

    def fake_process(sweep_id, frame_id):
        read.append(frame_id)
        with store.lock(sweep_id):
            st = store.load(sweep_id)
            next(f for f in st["frames"] if f["id"] == frame_id)["status"] = "done"
            store.save(st)
    monkeypatch.setattr(main, "process_frame", fake_process)
    c = TestClient(main.app)
    r = c.post("/api/sweeps", json={"mode": "live"}).json()
    sid, h = r["sweep"]["id"], {"X-Sweep-Token": r["token"]}
    c.post(f"/api/sweeps/{sid}/locale", json={"country": "GB"}, headers=h)
    return c, sid, h, read


def upload(c, sid, h, data):
    fid = c.post(f"/api/sweeps/{sid}/frames", files={"file": ("s.jpg", data, "image/jpeg")}, headers=h).json()["id"]
    end = time.monotonic() + 20
    while time.monotonic() < end:
        f = next(f for f in store.load(sid)["frames"] if f["id"] == fid)
        if f["status"] not in ("queued", "reading"):
            return f
        time.sleep(0.05)
    raise AssertionError("triage did not finish")


def test_pan_reads_new_views_bridges_jumps_and_the_tail(tmp_path, monkeypatch):
    c, sid, h, read = setup(tmp_path, monkeypatch)
    status = [upload(c, sid, h, crop(x))["status"] for x in (0, 200, 400, 600, 1100)]
    assert status == ["done", "covered", "done", "covered", "done"]
    time.sleep(0.3)
    frames = {f["id"]: f for f in store.load(sid)["frames"]}
    assert frames["fr-0004"]["status"] == "done" and "bridge" in frames["fr-0004"]["promoted"]   # 600 bridged 400 -> 1100
    assert frames["fr-0002"]["status"] == "covered" and frames["fr-0002"]["covered_by"] == "fr-0001"
    assert upload(c, sid, h, crop(1100))["status"] == "duplicate_view"
    assert upload(c, sid, h, crop(1110 - W // 4))["status"] == "covered"                          # back-pan, mostly seen
    main._read_tail(sid)
    time.sleep(0.3)
    assert store.load(sid)["frames"][-1]["status"] == "done"                                    # end of the walk is read
    assert sorted(read) == ["fr-0001", "fr-0003", "fr-0004", "fr-0005", "fr-0007"]


def test_a_mostly_seen_still_with_the_scale_card_is_read(tmp_path, monkeypatch):
    c, sid, h, read = setup(tmp_path, monkeypatch)
    upload(c, sid, h, crop(0))
    f = upload(c, sid, h, crop(150, card=True))
    assert f["status"] == "done" and f["triage"]["why"] == "scale card in view" and f["role"] == "read"


def test_a_closer_view_of_books_already_seen_is_read(tmp_path, monkeypatch):
    """The brief: the agent asks them to step closer when spines are unreadable. That photo lies wholly inside
    the last read one, so it used to be skipped as the same view."""
    c, sid, h, read = setup(tmp_path, monkeypatch)
    upload(c, sid, h, crop(0))
    assert upload(c, sid, h, closer(0, 1.1))["status"] == "duplicate_view"      # a slight lean is not new detail
    f = upload(c, sid, h, closer(0, 1.6))
    assert f["status"] == "done" and f["triage"]["why"].startswith("closer view"), f["triage"]
    assert 1.45 <= f["triage"]["closer"] <= 1.75
    assert upload(c, sid, h, closer(0, 1.6))["status"] == "duplicate_view"      # the same close view again


def test_books_hidden_by_the_scale_card_are_read_in_the_next_photo(tmp_path, monkeypatch):
    c, sid, h, read = setup(tmp_path, monkeypatch)
    first = upload(c, sid, h, crop(0, card=True))
    assert first["triage"]["scale_ref"] == "charuco"
    f = upload(c, sid, h, crop(0))
    assert f["status"] == "done" and f["triage"]["why"] == "the scale card hid some books in the last read photo"
    assert upload(c, sid, h, crop(0))["status"] == "duplicate_view"             # after that, back to normal


def test_a_hand_bringing_a_plain_card_into_a_seen_view_gets_it_read(tmp_path, monkeypatch):
    """A plain bank-card-size card is only found later by a model, so triage cannot see it; it sees that part of
    the view changed. The photo with the card is read (the card gives the scale), and so is the photo after it
    (the books the card and the hand covered)."""
    c, sid, h, read = setup(tmp_path, monkeypatch)
    upload(c, sid, h, crop(0))
    img = IMG[:, 0:W].copy()
    card = synthetic_shelf.put_id_card(img, [(260, 300), (560, 300), (560, 489), (260, 489)])
    f = upload(c, sid, h, cv2.imencode(".jpg", card, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    assert f["status"] == "done" and f["triage"]["why"].startswith("part of the view changed"), f["triage"]
    f = upload(c, sid, h, crop(0))
    assert f["status"] == "done" and f["triage"]["why"].startswith("part of the view changed"), f["triage"]
    assert upload(c, sid, h, crop(0))["status"] == "duplicate_view"


def test_removing_a_small_confirmed_id_card_gets_one_clean_read(tmp_path, monkeypatch):
    c, sid, h, read = setup(tmp_path, monkeypatch)
    corners = [(260, 200), (335, 200), (335, 247), (260, 247)]
    marked = synthetic_shelf.put_id_card(IMG[:, :W].copy(), corners)
    jpg = cv2.imencode(".jpg", marked)[1].tobytes()
    first = upload(c, sid, h, jpg)
    store.write_json(store.sweep_dir(sid) / "stages" / "card" / f"{first['id']}.json",
                     {"H": np.eye(3).tolist(), "corners_px": corners})
    assert upload(c, sid, h, jpg)["status"] == "duplicate_view"
    clean = upload(c, sid, h, crop(0))
    assert clean["status"] == "done" and clean["triage"]["changed"] < main.VIEW_CHANGED
    assert "ID card" in clean["triage"]["why"]
    assert upload(c, sid, h, crop(0))["status"] == "duplicate_view"


def test_explicit_clean_row_is_read_even_before_card_recognition(tmp_path, monkeypatch):
    c, sid, h, read = setup(tmp_path, monkeypatch)
    first = upload(c, sid, h, crop(0))
    fid = c.post(f"/api/sweeps/{sid}/frames?role=clean_row", files={"file": ("row.jpg", crop(0), "image/jpeg")},
                 headers=h).json()["id"]
    end = time.monotonic() + 10
    while fid not in read and time.monotonic() < end:
        time.sleep(.05)
    assert read == [first["id"], fid]
    assert store.load(sid)["frames"][-1]["triage"]["decision"] == "read"


def test_a_statement_about_a_covered_view_gets_it_read(tmp_path, monkeypatch):
    c, sid, h, read = setup(tmp_path, monkeypatch)
    upload(c, sid, h, crop(0))
    f = upload(c, sid, h, crop(200))
    assert f["status"] == "covered"
    main.record_statement(sid, "exclude", "those are not mine", via="button")   # within 8 s: refers to the latest photo
    time.sleep(0.3)
    f = next(x for x in store.load(sid)["frames"] if x["id"] == f["id"])
    assert f["status"] == "done" and "statement" in f["promoted"]


def test_a_wall_view_is_used_for_the_room_and_items_but_not_read_for_spines(tmp_path, monkeypatch):
    """Through the real process_frame: the wall view's reading is empty by design, so no spine requests are made
    and distant spines on that wall can never become extra books."""
    from app import pipeline
    from tests.test_room import wall_photo
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    calls = []
    monkeypatch.setattr(pipeline.spines, "read_spines", lambda *a, **k: calls.append("read") or (_ for _ in ()).throw(AssertionError))
    monkeypatch.setattr(pipeline.items_vision, "detect", lambda *a, **k: {"items": [], "provenance": {"cache": "test"}})
    # the live wall check asks the model for corners: no network in a unit test (it once timed out on a cache miss)
    monkeypatch.setattr(pipeline.corners, "locate", lambda *a, **k: {"visible": False, "points": [], "notes": "",
                                                                     "model": "fake", "cache": "fresh"})
    c = TestClient(main.app)
    r = c.post("/api/sweeps", json={"mode": "live"}).json()
    sid, h = r["sweep"]["id"], {"X-Sweep-Token": r["token"]}
    c.post(f"/api/sweeps/{sid}/locale", json={"country": "GB"}, headers=h)
    img, _, _ = wall_photo()
    f = upload(c, sid, h, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    end = time.monotonic() + 20
    while f["status"] in ("queued", "reading") and time.monotonic() < end:
        time.sleep(0.1); f = next(x for x in store.load(sid)["frames"] if x["id"] == f["id"])
    assert f["role"] == "wall" and f["status"] == "done" and f["spines"] == 0 and calls == []
    assert f["reader_cache"] == ["skipped"]


def test_a_photo_marked_wall_1_is_a_wall_view_without_a_printed_marker(tmp_path, monkeypatch):
    c, sid, h, read = setup(tmp_path, monkeypatch)
    upload(c, sid, h, crop(0))
    fid = c.post(f"/api/sweeps/{sid}/frames?source=camera_still&role=wall&wall=1",
                 files={"file": ("s.jpg", crop(0), "image/jpeg")}, headers=h).json()["id"]
    end = time.monotonic() + 20
    while time.monotonic() < end:
        f = next(x for x in store.load(sid)["frames"] if x["id"] == fid)
        if f["status"] not in ("queued", "reading"):
            break
        time.sleep(0.05)
    assert f["role"] == "wall" and f["wall_label"] == "1" and "marked by the claimant" in f["triage"]["why"]
    assert fid in read                                     # read as a wall view even though it repeats the last photo


def test_a_photo_with_a_page_on_the_wall_becomes_a_wall_photo_by_itself(tmp_path, monkeypatch):
    """No buttons: a photo with few spines is checked for a page on the wall; if one is found the photo is a wall
    photo (room only), and its spines would not be counted as books."""
    from app import pipeline
    from app.vision import corners, spines
    from tests.test_room import wall_photo_with_page
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    monkeypatch.setattr(pipeline.spines, "read_spines", lambda *a, **k: (spines.ShelfReading(spines=[], notes="a wall"), [{"model": "fake", "cache": "fresh"}]))
    monkeypatch.setattr(pipeline.items_vision, "detect", lambda *a, **k: {"items": [], "provenance": {"cache": "test"}})
    img, truth, (W, H), quad = wall_photo_with_page()
    page_points = [{"label": k, "point": [round(y / H * 1000), round(x / W * 1000)]} for k, (x, y) in zip(corners.LABELS["paper"], quad)]
    monkeypatch.setattr(corners, "locate", lambda data, kind, **k: {"visible": kind == "paper", "points": page_points if kind == "paper" else [],
                                                                     "notes": "", "model": "fake", "cache": "fresh"})
    c = TestClient(main.app)
    r = c.post("/api/sweeps", json={"mode": "live"}).json()
    sid, h = r["sweep"]["id"], {"X-Sweep-Token": r["token"]}
    c.post(f"/api/sweeps/{sid}/locale", json={"country": "GB"}, headers=h)
    c.post(f"/api/sweeps/{sid}/scale", json={"paper_w_mm": 175, "paper_h_mm": 250}, headers=h)
    f = upload(c, sid, h, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    end = time.monotonic() + 20
    while f["status"] in ("queued", "reading") and time.monotonic() < end:
        time.sleep(0.1); f = next(x for x in store.load(sid)["frames"] if x["id"] == f["id"])
    assert f["status"] == "done" and f["role"] == "wall" and f["wall_found"] == "a page on the wall"
    assert "Wall height unavailable" in f["wall_feedback"]          # neither the whole wall nor its height in view
