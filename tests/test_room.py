"""Room geometry and on-plane wall measurement. Labels: unit, synthetic (never real accuracy)."""
import cv2
import numpy as np
import pytest

from app import main, pipeline, room
from app.vision import corners, scale

PXMM = 0.8                                      # synthetic wall photo resolution (about a 4K photo of a 4 m wall)
WALL = (4200, 2600)                             # mm


def wall_photo(card_on_wall=True, crop_right=False, dst=None):
    """Synthetic photo of one wall (with floor and ceiling bands) and the card on it. Returns image, true corner
    points [y, x] 0-1000, and the photo size."""
    pad = 900                                  # floor and ceiling run out of the frame, as in a real room
    w, h = int(WALL[0] * PXMM), int((WALL[1] + 2 * pad) * PXMM)
    plane = np.full((h, w, 3), (205, 215, 222), np.uint8)
    plane[: int(pad * PXMM)] = (240, 240, 240)                          # ceiling
    plane[-int(pad * PXMM):] = (70, 100, 140)                           # floor
    side = int(scale.WALL_MARKER_MM * PXMM * (1 if card_on_wall else 0.7))      # 0.7 = a marker of the wrong size
    card = cv2.cvtColor(cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(scale.DICT), scale.WALL_MARKER_ID,
                                                      side, borderBits=1), cv2.COLOR_GRAY2BGR)
    card = cv2.copyMakeBorder(card, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))   # white paper margin
    cy, cx = int((pad + 1200) * PXMM), int(1500 * PXMM)
    plane[cy:cy + card.shape[0], cx:cx + card.shape[1]] = card
    W, H = 3840, 2160
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    dst = np.float32(dst or [(250, -260), (3500, -160), (3460, 2380), (290, 2440)])   # plane larger than the photo vertically
    Hc = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(plane, Hc, (W, H), borderValue=(40, 40, 40))
    if crop_right:
        img[:, 3300:] = 40
    def pt(x_mm, y_mm):
        q = Hc @ np.array([x_mm * PXMM, (y_mm + pad) * PXMM, 1.0])
        return [round(q[1] / q[2] / H * 1000), round(q[0] / q[2] / W * 1000)]
    truth = {"ceiling_left": pt(0, 0), "ceiling_right": pt(WALL[0], 0), "floor_left": pt(0, WALL[1]), "floor_right": pt(WALL[0], WALL[1])}
    return img, truth, (W, H)


def wall_photo_with_page(wall_mm=WALL, page_mm=(175, 250), dst=None, wall_bgr=(150, 170, 190), border_mm=0.0):
    """Synthetic photo of one wall with a ruled notebook page (blue lines, red margin) stuck on it instead of the
    printed marker. Returns image, true wall corners [y, x] 0-1000, photo size, and the page's corners in pixels."""
    pad = 900
    w, h = int(wall_mm[0] * PXMM), int((wall_mm[1] + 2 * pad) * PXMM)
    plane = np.full((h, w, 3), wall_bgr, np.uint8)                        # a painted wall (default darker than paper)
    plane[: int(pad * PXMM)] = (240, 240, 240)
    plane[-int(pad * PXMM):] = (70, 100, 140)
    pw, ph = page_mm
    k = 4                                                                  # draw the page finely, then shrink it
    page = np.full((int(ph * PXMM * k), int(pw * PXMM * k), 3), 248, np.uint8)
    for y in np.arange(30, ph, 7):
        cv2.line(page, (0, int(y * PXMM * k)), (page.shape[1], int(y * PXMM * k)), (215, 170, 140), 1)
    cv2.line(page, (int(25 * PXMM * k), 0), (int(25 * PXMM * k), page.shape[0]), (120, 120, 230), 2)
    if border_mm:                                                          # a dark marker line drawn along the edges
        bt = int(border_mm * PXMM * k)
        cv2.rectangle(page, (bt // 2, bt // 2), (page.shape[1] - bt // 2, page.shape[0] - bt // 2), (40, 40, 40), bt)
    page = cv2.resize(page, (int(pw * PXMM), int(ph * PXMM)), interpolation=cv2.INTER_AREA)
    px, py = int(1500 * PXMM), int((pad + 1100) * PXMM)
    plane[py:py + page.shape[0], px:px + page.shape[1]] = page
    W, H = 3840, 2160
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    dst = np.float32(dst or [(250, -260), (3500, -160), (3460, 2380), (290, 2440)])
    Hc = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(plane, Hc, (W, H), borderValue=(40, 40, 40))

    def to_px(x_mm, y_mm):
        q = Hc @ np.array([x_mm * PXMM, (y_mm + pad) * PXMM, 1.0])
        return q[:2] / q[2]

    def pt(x_mm, y_mm):
        x, y = to_px(x_mm, y_mm)
        return [round(y / H * 1000), round(x / W * 1000)]
    truth = {"ceiling_left": pt(0, 0), "ceiling_right": pt(wall_mm[0], 0), "floor_left": pt(0, wall_mm[1]),
             "floor_right": pt(wall_mm[0], wall_mm[1])}
    x0, y0 = 1500, 1100
    quad = np.float32([to_px(x0, y0), to_px(x0 + pw, y0), to_px(x0 + pw, y0 + ph), to_px(x0, y0 + ph)])
    return img, truth, (W, H), quad


def test_wall_measured_with_a_notebook_page_of_measured_size():
    """No printer: a ruled notebook page of measured size on the wall. Rough model points on the page are snapped to
    its edges; the wall's located corners are then measured on the page's plane."""
    img, truth, (W, H), quad = wall_photo_with_page()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rng = np.random.default_rng(3)
    for _ in range(5):
        pts = quad + rng.uniform(-0.04, 0.04, quad.shape) * np.linalg.norm(quad[2] - quad[0])
        page = scale.paper_from_points(gray, pts, (175, 250))
        assert page.get("H"), page
        ans = {"visible": True, "points": [{"label": k, "point": v} for k, v in truth.items()]}
        m = corners.measure(ans, page["H"], W, H, "wall")
        assert m["ok"] and m["width_m"] == pytest.approx(4.2, rel=0.02) and m["height_m"] == pytest.approx(2.6, rel=0.02)
    wrong = scale.paper_from_points(gray, quad, (210, 297))          # A4 assumed for a smaller page: off by 20%
    m = corners.measure({"visible": True, "points": [{"label": k, "point": v} for k, v in truth.items()]},
                        wrong["H"], W, H, "wall")
    assert m["width_m"] == pytest.approx(4.2 * 210 / 175, rel=0.03)  # why the page's real size must be typed in


def test_rectangle_from_two_walls():
    r = room.assemble([{"width_m": 4.0, "height_m": 2.5, "photo": "a"}, {"width_m": 3.0, "height_m": 2.5, "photo": "b"}], [])
    assert (r["length_m"], r["width_m"], r["floor_area_m2"]) == (4.0, 3.0, 12.0)
    assert r["floor_area_ft2"] == round(12 * 10.7639, 1) and r["wall_area_m2"] == 35.0      # 2*(4+3)*2.5
    assert r["shape"] == "rectangle (assumed)" and r["shelved_wall_area_m2"] is None


def test_four_walls_consistent_and_inconsistent():
    ok = [{"width_m": w, "height_m": 2.4, "photo": str(i)} for i, w in enumerate([4.0, 3.0, 4.1, 3.05])]
    r = room.assemble(ok, [{"width_m": 1.2, "height_m": 2.0, "photo": "u"}])
    assert r["floor_area_m2"] == pytest.approx(4.05 * 3.025, abs=0.01) and r["shelved_wall_area_m2"] == 2.4
    bad = [{"width_m": w, "height_m": 2.4, "photo": str(i)} for i, w in enumerate([4.0, 3.0, 5.2, 3.0])]
    r = room.assemble(bad, [])
    assert r["floor_area_m2"] is None and any("not be rectangular" in w for w in r["withheld"])


def test_l_shaped_room_from_all_walls_and_turns():
    # 5 x 4 m minus a 2 x 2 m corner = 16 m2
    walls = [{"width_m": w, "height_m": 2.5, "photo": str(i)} for i, w in enumerate([5, 2, 2, 2, 3, 4])]
    r = room.assemble(walls, [], turns=["left", "left", "right", "left", "left", "left"])
    assert r["floor_area_m2"] == 16.0 and r["shape"] == "rectilinear, 6 walls"
    assert (r["length_m"], r["width_m"]) == (5.0, 4.0) and r["wall_area_m2"] == 18 * 2.5


def test_incomplete_boundary_is_withheld():
    walls = [{"width_m": w, "height_m": 2.5, "photo": str(i)} for i, w in enumerate([5, 2, 2, 2, 3])]
    r = room.assemble(walls, [], turns=["left", "left", "right", "left", "left"])
    assert r["floor_area_m2"] is None and r["wall_area_m2"] is None
    assert any("do not close" in w for w in r["withheld"])
    r = room.assemble([{"width_m": 4.0, "height_m": 2.5, "photo": "a"}], [])
    assert r["floor_area_m2"] is None and r["height_m"] == 2.5


def test_wall_measured_on_its_own_plane_from_located_corners():
    img, truth, (W, H) = wall_photo()
    card = scale.detect(img)
    assert card and card["kind"] == "wall_marker"                # the shelf card would be too small at wall distance
    ans = {"visible": True, "points": [{"label": k, "point": v} for k, v in truth.items()]}
    m = corners.measure(ans, card["H"], W, H, "wall")
    assert m["ok"] and m["width_m"] == pytest.approx(4.2, rel=0.02) and m["height_m"] == pytest.approx(2.6, rel=0.02)


def test_hidden_corner_or_wrong_scale_is_withheld():
    img, truth, (W, H) = wall_photo()
    card = scale.detect(img)
    hidden = {"visible": False, "points": [{"label": k, "point": v} for k, v in truth.items() if k != "floor_right"]}
    assert not corners.measure(hidden, card["H"], W, H, "wall")["ok"]
    small, truth2, _ = wall_photo(card_on_wall=False)          # a smaller card (wrong size) makes the wall look 1.4x bigger
    c2 = scale.detect(small)
    if c2:
        m = corners.measure({"visible": True, "points": [{"label": k, "point": v} for k, v in truth2.items()]}, c2["H"], W, H, "wall")
        assert not m["ok"] or m["width_m"] > 5.5                 # never silently right; implausible values are refused


def test_room_from_wall_1_and_wall_2_photos_with_a_page(tmp_path, monkeypatch):
    """The claimant tapped Wall 1 twice (a second chance) and Wall 2 once. Each wall is measured once, on its page;
    the second Wall 1 photo costs no model call."""
    import hashlib
    import json
    from app import pipeline
    stages, frames_dir = tmp_path / "stages", tmp_path / "frames"
    (stages / "read").mkdir(parents=True)
    frames_dir.mkdir()
    answers, frames = {}, []
    shots = [("fr-0001", "1", (4200, 2600)), ("fr-0002", "1", (4200, 2600)), ("fr-0003", "2", (3100, 2600))]
    for i, (fid, label, wall_mm) in enumerate(shots):
        img, truth, (W, H), quad = wall_photo_with_page(wall_mm=wall_mm, dst=[(250 + 9 * i, -260), (3500, -160), (3460, 2380), (290, 2440)])
        data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        (frames_dir / f"{fid}.jpg").write_bytes(data)
        (stages / "read" / f"{fid}.json").write_text(json.dumps({"reading": {"spines": []}}), encoding="utf-8")
        sha = hashlib.sha256(data).hexdigest()
        answers[(sha, "wall")] = {"visible": True, "points": [{"label": k, "point": v} for k, v in truth.items()]}
        answers[(sha, "paper")] = {"visible": True, "points": [
            {"label": k, "point": [round((y + 4) / H * 1000), round((x - 3) / W * 1000)]}
            for k, (x, y) in zip(corners.LABELS["paper"], quad)]}
        frames.append({"id": fid, "width": W, "height": H, "status": "done", "role": "wall", "wall_label": label})
    calls = []

    def fake_locate(data, kind, **k):
        calls.append(kind)
        return {**answers[(hashlib.sha256(data).hexdigest(), kind)], "notes": "", "model": "fake", "cache": "fresh"}
    monkeypatch.setattr(corners, "locate", fake_locate)
    r = pipeline.room_stage(stages, frames, "live", paper_mm=(175, 250))
    assert calls == ["paper", "wall", "floor_width", "paper", "wall", "floor_width"]   # fr-0002 (wall 1 again) was not needed
    assert r["walls_measured"] == 2 and r["length_m"] == pytest.approx(4.2, rel=0.02) and r["width_m"] == pytest.approx(3.1, rel=0.02)
    assert r["floor_area_m2"] == pytest.approx(4.2 * 3.1, rel=0.04)
    assert "175 x 250 mm, measured by the claimant" in r["scale_method"]


def test_walls_are_found_and_told_apart_without_buttons(tmp_path, monkeypatch):
    """No Wall 1/2 buttons: wall A photographed twice (a step sideways) and wall B once. The repeat is recognised as
    the same wall (same size, page at the same spot), so the room has two walls, not three."""
    import hashlib
    import json
    from app import pipeline
    stages, frames_dir = tmp_path / "stages", tmp_path / "frames"
    (stages / "read").mkdir(parents=True)
    frames_dir.mkdir()
    answers, frames = {}, []
    shots = [("fr-0001", (4200, 2600), 0), ("fr-0002", (4200, 2600), 40), ("fr-0003", (3100, 2600), 0)]
    for fid, wall_mm, step in shots:
        img, truth, (W, H), quad = wall_photo_with_page(wall_mm=wall_mm, dst=[(250 + step, -260), (3500 + step, -160), (3460, 2380), (290, 2440)])
        data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        (frames_dir / f"{fid}.jpg").write_bytes(data)
        (stages / "read" / f"{fid}.json").write_text(json.dumps({"reading": {"spines": []}}), encoding="utf-8")
        sha = hashlib.sha256(data).hexdigest()
        answers[(sha, "wall")] = {"visible": True, "points": [{"label": k, "point": v} for k, v in truth.items()]}
        answers[(sha, "paper")] = {"visible": True, "points": [
            {"label": k, "point": [round((y + 4) / H * 1000), round((x - 3) / W * 1000)]}
            for k, (x, y) in zip(corners.LABELS["paper"], quad)]}
        frames.append({"id": fid, "width": W, "height": H, "status": "done", "role": "wall"})
    monkeypatch.setattr(corners, "locate", lambda data, kind, **k: {
        **answers[(hashlib.sha256(data).hexdigest(), kind)], "notes": "", "model": "fake", "cache": "fresh"})
    r = pipeline.room_stage(stages, frames, "live", paper_mm=(175, 250))
    assert r["walls_measured"] == 2 and r["floor_area_m2"] == pytest.approx(4.2 * 3.1, rel=0.04)
    groups = [m for m in r["measurements"] if "same_wall_photos" in m]
    assert [g["same_wall_photos"] for g in groups] == [["fr-0001", "fr-0002"], ["fr-0003"]]


@pytest.mark.parametrize("border_mm", [1.5, 6.0])
def test_a_white_page_with_a_drawn_dark_border_on_a_white_wall(border_mm):
    """The operator's walls and page are both white, so they drew a dark line along the page's edges. The line has
    an outer and an inner edge; the sheet's edge is the outer one (a 6 mm line measured the wall 8% too big before)."""
    img, truth, (W, H), quad = wall_photo_with_page(wall_bgr=(236, 236, 234), border_mm=border_mm)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rng = np.random.default_rng(7)
    for _ in range(5):
        pts = quad + rng.uniform(-0.04, 0.04, quad.shape) * np.linalg.norm(quad[2] - quad[0])
        page = scale.paper_from_points(gray, pts, (175, 250))
        assert page.get("H"), page
        m = corners.measure({"visible": True, "points": [{"label": k, "point": v} for k, v in truth.items()]},
                            page["H"], W, H, "wall")
        assert m["ok"] and m["width_m"] == pytest.approx(4.2, rel=0.03) and m["height_m"] == pytest.approx(2.6, rel=0.03)


def test_wall_height_alone_when_the_wall_ends_are_hidden(tmp_path, monkeypatch):
    """The operator keeps only the wall height: in a narrow hallway a chair hides the wall's bottom corners, but the
    floor below the page and the ceiling above it are in view. Floor and wall area stay withheld."""
    import hashlib
    import json
    from app import pipeline
    stages, frames_dir = tmp_path / "stages", tmp_path / "frames"
    (stages / "read").mkdir(parents=True)
    frames_dir.mkdir()
    img, truth, (W, H), quad = wall_photo_with_page()
    data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    (frames_dir / "fr-0001.jpg").write_bytes(data)
    (stages / "read" / "fr-0001.json").write_text(json.dumps({"reading": {"spines": []}}), encoding="utf-8")
    t = (1500 + 175 / 2) / WALL[0]                                   # the page's centre along the wall
    lerp = lambda a, b: [round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t)]
    answers = {"paper": {"visible": True, "points": [{"label": k, "point": [round(y / H * 1000), round(x / W * 1000)]}
                                                     for k, (x, y) in zip(corners.LABELS["paper"], quad)]},
               "wall": {"visible": False, "points": []},
               "wall_height": {"visible": True, "points": [
                   {"label": "floor_below", "point": lerp(truth["floor_left"], truth["floor_right"])},
                   {"label": "ceiling_above", "point": lerp(truth["ceiling_left"], truth["ceiling_right"])}]}}
    calls = []
    monkeypatch.setattr(corners, "locate", lambda data, kind, **k: calls.append(kind) or
                        {**answers[kind], "notes": "", "model": "fake", "cache": "fresh"})
    frames = [{"id": "fr-0001", "width": W, "height": H, "status": "done", "role": "wall"}]
    r = pipeline.room_stage(stages, frames, "live", paper_mm=(175, 250))
    assert calls == ["paper", "wall", "wall_height", "floor_width"]      # floor width only after a verified height
    assert r["height_m"] == pytest.approx(2.6, rel=0.03) and r["walls_measured"] == 0
    assert r["floor_area_m2"] is None and r["wall_area_m2"] is None


def test_the_ceiling_point_is_snapped_to_where_the_wall_ends(tmp_path):
    """Practice run 4: the model put the ceiling on the door frame's top, then inside the ceiling. The point is moved
    to the strongest horizontal edge between the model's point and the door frame: where the wall ends."""
    from app import pipeline
    img = np.full((1000, 600), 205, np.uint8)
    rng = np.random.default_rng(0)
    img[:100] = (150 + rng.integers(0, 20, (100, 600))).astype(np.uint8)        # textured ceiling above y = 100
    cv2.rectangle(img, (200, 200), (400, 900), 235, -1)                            # a door, its frame top at y = 200
    cv2.rectangle(img, (190, 190), (410, 200), 240, -1)
    path = tmp_path / "wall.jpg"
    cv2.imwrite(str(path), img)
    ans = {"visible": True, "points": [{"label": "floor_below", "point": [900, 500]},
                                       {"label": "door_top", "point": [195, 500]},
                                       {"label": "ceiling_above", "point": [5, 500]}]}
    snapped = pipeline._snap_ceiling(path, ans)
    y = next(p["point"][0] for p in snapped["points"] if p["label"] == "ceiling_above")
    assert 95 <= y <= 105 and snapped["ceiling_snapped_from"] == ans["points"]


def test_area_of_each_wall_shown_whole_without_a_closed_floor():
    r = room.assemble([{"width_m": 1.2, "height_m": 2.25, "photo": "a"}], [])
    assert r["walls_shown"] == [{"photo": "a", "width_m": 1.2, "height_m": 2.25, "area_m2": 2.7}]
    assert r["walls_shown_area_m2"] == 2.7 and r["floor_area_m2"] is None and r["wall_area_m2"] is None


def test_a_ceiling_or_floor_on_the_photo_border_is_not_in_view():
    """Books-and-walls practice run (2026-11-20): the ceiling was out of the photo, the model pointed at the top
    border, and the wall came out 2.79 m for a 2.27 m room."""
    def ans(ceiling, floor):
        return {"visible": True, "points": [{"label": "ceiling_above", "point": ceiling}, {"label": "floor_below", "point": floor}]}
    assert "ceiling not in the photo" in pipeline._height_point_at_edge(ans([1, 495], [693, 495]))       # no seam found
    assert "floor not in the photo" in pipeline._height_point_at_edge(ans([120, 495], [998, 495]))
    assert pipeline._height_point_at_edge(ans([120, 495], [850, 495])) is None
    door = {"visible": True, "points": [{"label": "ceiling_above", "point": [105, 657]}, {"label": "door_top", "point": [105, 657]},
                                        {"label": "floor_below", "point": [723, 657]}]}
    assert "not located above the door" in pipeline._height_point_at_edge(door)       # both on the door top: 1.97 m


def test_three_cartons_at_a_door_do_not_make_a_shelf_photo():
    """Same run: three cartons at the foot of a door read as three spines (one "identified" as a book called Whole
    Milk); the photo was taken for a shelf. Spines covering under 10% of a photo send it to the wall-page check."""
    cartons = {"spines": [{"box_2d": [870, 120 + 60 * i, 905, 175 + 60 * i]} for i in range(3)]}
    shelf = {"spines": [{"box_2d": [100, 80 * i, 900, 80 * i + 70]} for i in range(8)]}
    assert pipeline.spine_cover(cartons) < main.WALL_SPINE_COVER < pipeline.spine_cover(shelf)


def test_a_page_with_one_bad_corner_cannot_give_a_wall_height():
    """Practice run 9 (2026-11-20): one page corner 10 px off tilted the page's perspective; 2.84 m for 2.27 m. The
    plain page scale (240 mm over its sides in pixels) gives 2.21 m; disagreement above 15% withholds."""
    page = {"corners_px": [[982, 1396], [1223, 1401], [1209, 1725], [982, 1721]], "paper_mm": [180.0, 240.0]}
    frame = {"width": 2160, "height": 3840}
    answer = {"points": [{"label": "ceiling_above", "point": [124, 497]}, {"label": "floor_below", "point": [903, 497]}]}
    assert pipeline._page_scale_disagreement(answer, page, frame, 2.843, 1.0) > pipeline.PAGE_CROSSCHECK_MAX
    assert pipeline._page_scale_disagreement(answer, page, frame, 2.30, 1.0) < pipeline.PAGE_CROSSCHECK_MAX


def test_floor_width_is_the_distance_between_the_two_floor_corners_on_the_wall_plane():
    """Operator's request (2026-11-20): the floor's width along the wall photographed (tape 0.90 m)."""
    H = np.diag([0.5, 0.5, 1.0])                          # 0.5 mm per pixel on the wall plane
    ans = {"visible": True, "points": [{"label": "floor_left", "point": [900, 100]}, {"label": "floor_right", "point": [900, 550]}]}
    r = corners.measure(ans, H, 4000, 3000, "floor_width")
    assert r["ok"] and r["floor_width_m"] == pytest.approx(0.9, abs=0.001)          # 1800 px x 0.5 mm
    hidden = {"visible": False, "points": [{"label": "floor_left", "point": [900, 100]}]}
    assert not corners.measure(hidden, H, 4000, 3000, "floor_width")["ok"]           # a hidden corner: no width


@pytest.mark.parametrize("retry_has_ceiling", [True, False])
def test_room_uses_covered_wall_photo_after_an_inventory_failure(tmp_path, monkeypatch, retry_has_ceiling):
    """The wall stage can use a saved page and a better overlapping still without spine results."""
    stages = tmp_path / "stages"
    images = tmp_path / "frames"
    images.mkdir()
    bad, better = "fr-0001", "fr-0002"
    for fid, intensity in [(bad, 130), (better, 160)]:
        cv2.imwrite(str(images / f"{fid}.jpg"), np.full((1000, 1000), intensity, np.uint8))
    page = {"kind": "paper", "H": np.diag([2., 3., 1.]).tolist(), "paper_mm": [180, 240],
            "corners_px": [[455, 460], [545, 460], [545, 540], [455, 540]]}
    pipeline.store.write_json(stages / "paper" / f"{bad}.json", page)
    monkeypatch.setattr(pipeline, "paper_stage", lambda *args, **kwargs: page)
    floor = {"floor_left": [900, 250], "floor_right": [900, 750]}
    wall = {**floor, "ceiling_left": [100, 250], "ceiling_right": [100, 750]}
    calls = []

    def locate(data, kind, **kwargs):
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        retry = image[0, 0] == 160
        calls.append((retry, kind))
        points = (wall if kind == "wall" and retry_has_ceiling else floor if kind == "floor_width" else {})
        return {"visible": retry and bool(points), "points": [{"label": k, "point": v} for k, v in points.items()]}

    monkeypatch.setattr(corners, "locate", locate)
    frames = [{"width": 1000, "height": 1000, "id": bad, "status": "failed"},
              {"width": 1000, "height": 1000, "id": better, "status": "covered", "covered_by": bad}]
    result = pipeline.room_stage(stages, frames, "live", paper_mm=(180, 240))
    assert (result["width_m"], result["floor_width_m"], result["floor_width_photo"]) == (1.0, 1.0, better)
    assert result["supporting_photos"] == [better]
    assert result["height_m"] == (2.4 if retry_has_ceiling else None)
    assert result.get("walls_shown_area_m2") == (2.4 if retry_has_ceiling else None)
    assert result["length_m"] is None and result["floor_area_m2"] is None
    assert (True, "floor_width") in calls
