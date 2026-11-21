"""Metric scale from a printed ChArUco card, applied only where it is geometrically valid.

The card defines millimetres on ITS plane: a homography maps photo pixels on that plane to mm. It is
valid for spines only if the card lies flat on the same plane as the spine fronts (held against them).
Step 4.2 already puts every photo of a shelf region onto one shared plane; so one card sighting scales
the whole region — provided the card is on that plane. Checks:
  * parallax: if the card is seen in two photos of a region, the shelf-plane alignment between those
    photos must also carry the card's corners (a card held in front of the shelf moves differently);
  * plausibility: the median measured book height must be 10–45 cm.
Otherwise the measurements are withheld (null) with the reason.
"""
from __future__ import annotations

import cv2
import numpy as np

SQUARES_X, SQUARES_Y = 5, 7
NOMINAL_SQUARE_MM = 30.0
MARKER_RATIO = 0.75
DICT = cv2.aruco.DICT_4X4_50
MIN_CORNERS = 6
WALL_MARKER_ID = 40             # a single large marker for whole-wall photos (the card is too small there)
WALL_MARKER_MM = 180.0          # nominal printed side on A4; same printer scaling as the card is assumed
ID_CARD_MM = (85.60, 53.98)     # ISO/IEC 7810 ID-1: bank cards and most university / staff ID cards
ID_ASPECT = ID_CARD_MM[0] / ID_CARD_MM[1]
ID_ASPECT_RANGE = (1.30, 1.90)  # rough shape check on the pointed corners (perspective, pointing error)
ID_ASPECT_TOL = 0.15            # after snapping: side ratio in the photo within 15% of 85.60 / 53.98 (about 25 degrees off-axis)
AMBIGUITY_MARGIN = 0.06         # withhold when a clearly different card outline scores within this
ID_MIN_LONG_PX = 150            # a smaller card cannot be located precisely enough (about 4% error at 120 px)
PAPER_MIN_LONG_PX = 100         # a sheet of paper on a wall, seen from across the room


def board(square_mm: float = NOMINAL_SQUARE_MM):
    d = cv2.aruco.getPredefinedDictionary(DICT)
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), square_mm, square_mm * MARKER_RATIO, d)


def detect(img: np.ndarray, square_mm: float = NOMINAL_SQUARE_MM) -> dict | None:
    """Find the card. Returns {"H": photo px -> card mm, "corners": n, "corners_px": [...], "ids": [...],
    "reproj_mm": RMS error} or None if fewer than MIN_CORNERS corners are found."""
    b = board(square_mm)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    det = cv2.aruco.CharucoDetector(b)
    ch_corners, ch_ids, _, _ = det.detectBoard(gray)
    if ch_ids is None or len(ch_ids) < MIN_CORNERS:
        return detect_wall_marker(gray, square_mm)
    obj = b.getChessboardCorners()[ch_ids.flatten()][:, :2].astype(np.float32)        # mm on the card
    px = ch_corners.reshape(-1, 2).astype(np.float32)
    H, mask = cv2.findHomography(px, obj, cv2.RANSAC, 2.0)
    if H is None:
        return None
    proj = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - obj) ** 2, axis=1))))
    return {"H": H.tolist(), "corners": int(len(ch_ids)), "ids": ch_ids.flatten().tolist(),
            "corners_px": px.tolist(), "reproj_mm": round(rms, 3), "square_mm": square_mm, "kind": "charuco"}


def detect_wall_marker(gray: np.ndarray, square_mm: float = NOMINAL_SQUARE_MM) -> dict | None:
    """The single large ArUco marker (id 40). Its 4 corners define the plane; size scaled like the card."""
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or WALL_MARKER_ID not in ids.flatten():
        return None
    c = corners[list(ids.flatten()).index(WALL_MARKER_ID)].reshape(4, 2).astype(np.float32)
    side = WALL_MARKER_MM * square_mm / NOMINAL_SQUARE_MM
    obj = np.float32([(0, 0), (side, 0), (side, side), (0, side)])
    H = cv2.getPerspectiveTransform(c, obj)
    return {"H": H.tolist(), "corners": 4, "ids": [1000, 1001, 1002, 1003], "corners_px": c.tolist(),
            "reproj_mm": 0.0, "square_mm": square_mm, "kind": "wall_marker"}


def _order(q: np.ndarray) -> np.ndarray:
    """Four points -> top-left, top-right, bottom-right, bottom-left (image coordinates)."""
    c = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]       # clockwise on screen, from the left
    start = int(np.argmin(q.sum(axis=1)))                                 # top-left: smallest x + y
    return np.roll(q, -start, axis=0).astype(np.float32)


def _card_shape(q: np.ndarray, target: float = ID_ASPECT, spread=ID_ASPECT_RANGE) -> tuple[bool, float]:
    """Is this quadrilateral shaped like the reference (long/short side ratio `target`) seen roughly face-on?
    Returns (ok, long/short side ratio in the photo)."""
    sides = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    if min(sides) <= 0:
        return False, 0.0
    across, down = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
    aspect = max(across, down) / min(across, down)
    if not (0.75 <= sides[0] / sides[2] <= 1.33 and 0.75 <= sides[1] / sides[3] <= 1.33):
        return False, aspect                                              # strong perspective or not a rectangle
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cos = abs(float(np.dot(a, b))) / (np.linalg.norm(a) * np.linalg.norm(b))
        if cos > 0.34:                                                    # corner angle outside 70-110 degrees
            return False, aspect
    lo, hi = spread
    return target * lo / ID_ASPECT <= aspect <= target * hi / ID_ASPECT, aspect


def _side_lines(t: np.ndarray, cands: list[np.ndarray], keep: int = 3, tol: float = 1.5, trials: int = 300,
                rng=None) -> list[tuple[float, float, int]]:
    """Straight lines o = a + b*t (o: offset across the side, t: position along it) through edge candidates,
    best first by the number of sample positions they pass near. A card edge runs the whole side; a book edge
    behind the card runs only part of it. Up to `keep` clearly different lines are returned."""
    rng = rng or np.random.default_rng(0)
    idx = [j for j, c in enumerate(cands) if len(c)]
    if len(idx) < 2:
        return []
    found = []
    for _ in range(trials):
        j1, j2 = rng.choice(idx, 2, replace=False)
        if t[j2] == t[j1]:
            continue
        o1, o2 = rng.choice(cands[j1]), rng.choice(cands[j2])
        bb = (o2 - o1) / (t[j2] - t[j1])
        if abs(bb) > 0.15:
            continue
        aa = o1 - bb * t[j1]
        tt, oo = [], []
        for j in idx:
            r = cands[j] - (aa + bb * t[j])
            k = int(np.argmin(np.abs(r)))
            if abs(r[k]) <= tol:
                tt.append(t[j]); oo.append(cands[j][k])
        if len(tt) >= 2:
            bb2, aa2 = np.polyfit(tt, oo, 1)
            found.append((float(aa2), float(bb2), len(tt)))
    found.sort(key=lambda f: -f[2])
    mid = float(np.mean(t))
    out = []
    for f in found:
        if all(abs((f[0] + f[1] * mid) - (g[0] + g[1] * mid)) > 3 for g in out):
            out.append(f)
        if len(out) == keep:
            break
    return out


def _angle(u, v) -> float:
    """Angle in degrees between two line directions (0 = parallel, either way round)."""
    c = abs(float(np.dot(u, v))) / (float(np.linalg.norm(u)) * float(np.linalg.norm(v)))
    return float(np.degrees(np.arccos(min(1.0, c))))


def _corners_from_lines(lines) -> np.ndarray | None:
    out = []
    for i in range(4):                       # corner i joins side i-1 and side i
        (a, u), (b, v) = lines[i - 1], lines[i]
        m = np.array([[u[0], -v[0]], [u[1], -v[1]]], np.float64)
        if abs(np.linalg.det(m)) < 1e-9:
            return None
        s = np.linalg.solve(m, (b - a).astype(np.float64))[0]
        out.append(a + u * s)
    return np.float32(out)


def _refine_sides(gray: np.ndarray, q: np.ndarray, polarity: int, target: float = ID_ASPECT,
                  spread=ID_ASPECT_RANGE, aspect_weight: float = 4.0, outermost: bool = False,
                  n: int = 48) -> np.ndarray | None:
    """Sharp corners from rough ones. Along each side, every clear brightness step across it with the card's
    polarity (+1: card brighter than its surroundings, -1: darker; 0: either) is a candidate, and the straight
    lines through candidates at the most positions are kept (a finger or a book edge breaks a line only
    locally). Of the combinations of one line per side, the one with the most support and a card's side ratio
    (85.60 : 53.98) and near-parallel opposite sides wins: a side against a book of the same colour is weak, but
    the card's known shape decides.
    The polarity keeps a dark stripe printed near a light card's edge from being taken for the edge. Rounded
    corners are skipped. q runs clockwise on screen (TL, TR, BR, BL), so each side's normal points inward."""
    g = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    options = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        L = float(np.linalg.norm(p1 - p0))
        d = (p1 - p0) / L
        inward = np.float32([-d[1], d[0]])
        reach = max(3, int(0.08 * L))
        offs = np.arange(-reach, reach + 1, dtype=np.float32)
        ts = np.linspace(0.15, 0.85, n) * L
        # brightness step across the side, sampled between pixels (bilinear): brighter inward gives > 0
        mx = (p0[0] + d[0] * ts[:, None] + inward[0] * offs[None, :]).astype(np.float32)
        my = (p0[1] + d[1] * ts[:, None] + inward[1] * offs[None, :]).astype(np.float32)
        step = (cv2.remap(gx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) * inward[0] +
                cv2.remap(gy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) * inward[1])
        def peaks(prof, strong=None):            # local maxima above a threshold, located to a fraction of a pixel
            strong = strong or max(0.15 * float(np.median(prof.max(axis=1))), 1e-3)
            found = []
            for pr in prof:
                k = np.where((pr[1:-1] >= strong) & (pr[1:-1] >= pr[:-2]) & (pr[1:-1] >= pr[2:]))[0] + 1
                a, b, c = pr[k - 1], pr[k], pr[k + 1]
                den = a - 2 * b + c
                delta = np.where(np.abs(den) > 1e-6, 0.5 * (a - c) / np.where(np.abs(den) > 1e-6, den, 1.0), 0.0)
                found.append(offs[k] + np.clip(delta, -0.5, 0.5))
            return found
        main = step * polarity if polarity else np.abs(step)
        lines = [f for f in _side_lines(ts, peaks(main), keep=4) if f[2] >= n // 4]
        if not lines:
            return None
        if outermost:          # a sheet's edge is its outermost straight line; lines inside it are print or a drawn border
            mid = float(np.mean(ts))
            at = lambda f: f[0] + f[1] * mid
            best = min((f for f in lines if f[2] >= 0.6 * lines[0][2]), key=at)
            if polarity:       # a dark line drawn along the edge: its outer side (darker inward) lies just outside,
                # about as strong as the inner side; faint ringing beside a plain page does not count
                band_min = 0.4 * float(np.median(main.max(axis=1)))
                band = [f for f in _side_lines(ts, peaks(-step * polarity, max(band_min, 1e-3)), keep=4)
                        if f[2] >= 0.6 * best[2] and 0 < at(best) - at(f) <= 0.05 * L]
                if band:
                    best = max(band, key=at)     # the nearest such edge outside: the sheet's edge
            lines = [best]
        options.append([((p0 + inward * aa).astype(np.float64), (d + inward * bb).astype(np.float64), hits)
                        for aa, bb, hits in lines])
    scored = []
    for c0 in options[0]:
        for c1 in options[1]:
            for c2 in options[2]:
                for c3 in options[3]:
                    combo = (c0, c1, c2, c3)
                    corners = _corners_from_lines([(c[0], c[1]) for c in combo])
                    if corners is None:
                        continue
                    ok, aspect = _card_shape(corners, target, spread)
                    if not ok:
                        continue
                    err = abs(aspect / target - 1)
                    skew = _angle(combo[0][1], combo[2][1]) + _angle(combo[1][1], combo[3][1])   # degrees
                    scored.append((sum(c[2] for c in combo) / (4 * n) - aspect_weight * err - 0.015 * skew, corners))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    best_score, best = scored[0]
    diag = float(np.linalg.norm(best[2] - best[0]))
    for score, corners in scored[1:]:            # a clearly different outline that fits almost as well: ambiguous
        if float(np.max(np.linalg.norm(corners - best, axis=1))) > 0.02 * diag:
            if best_score - score < AMBIGUITY_MARGIN:
                return None
            break
    return best


def _polarity(gray: np.ndarray, q: np.ndarray) -> int:
    """+1 if the card is brighter than a band just outside it, -1 if darker, 0 if unclear."""
    c = q.mean(axis=0)
    inner, outer, ring = np.zeros(gray.shape[:2], np.uint8), np.zeros(gray.shape[:2], np.uint8), np.zeros(gray.shape[:2], np.uint8)
    cv2.fillPoly(inner, [np.round((q - c) * 0.8 + c).astype(np.int32)], 1)
    cv2.fillPoly(outer, [np.round((q - c) * 1.35 + c).astype(np.int32)], 1)
    cv2.fillPoly(ring, [np.round((q - c) * 1.12 + c).astype(np.int32)], 1)
    band = (outer > 0) & (ring == 0)
    if not inner.any() or not band.any():
        return 0
    diff = float(np.median(gray[inner > 0])) - float(np.median(gray[band]))
    return 1 if diff > 12 else (-1 if diff < -12 else 0)


def rect_from_points(gray: np.ndarray, pts_px, size_mm: tuple[float, float], *, kind: str, min_long_px: float,
                     what: str, hint: str, id_base: int, spread=ID_ASPECT_RANGE, aspect_tol: float = ID_ASPECT_TOL,
                     aspect_weight: float = 4.0, oriented: bool = False, outermost: bool = False) -> dict:
    """Scale from a flat rectangle of known size lying on the plane, given its four corners as pointed at by a model
    (rough). Each side is snapped to the rectangle's edge in the image and the corners recomputed; the result must
    still have the rectangle's side ratio, else it is withheld. size_mm: the two sides; with oriented=True they are
    (width left to right, height top to bottom) as the rectangle hangs, otherwise the longer side is matched to the
    longer side in the photo. Returns a dict like `detect` or {"reason": ...} without "H"."""
    long_mm, short_mm = max(size_mm), min(size_mm)
    target = long_mm / short_mm
    q = _order(np.float32(pts_px).reshape(4, 2))
    ok, aspect = _card_shape(q, target, spread)
    if not ok:
        return {"reason": f"the pointed corners do not form the {what}'s shape (side ratio {aspect:.2f}, "
                          f"expected {target:.2f})"}
    long_px = max(float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4))
    if long_px < min_long_px:
        return {"reason": f"the {what} is too small in the photo ({long_px:.0f} px long)"}
    pol = _polarity(gray, q)
    fine = _refine_sides(gray, q, pol, target, spread, aspect_weight, outermost)
    if fine is None:
        return {"reason": f"the {what}'s edges are not clear enough to measure ({hint})"}
    fine = _order(fine)
    diag = float(np.linalg.norm(q[2] - q[0]))
    moved = float(np.max(np.linalg.norm(fine - q, axis=1))) / diag
    ok, aspect = _card_shape(fine, target, spread)
    if moved > 0.12 or not ok or abs(aspect / target - 1) > aspect_tol:
        return {"reason": f"the {what}'s outline is unclear (side ratio {aspect:.2f}, corners moved {moved:.0%})"}
    across = np.linalg.norm(fine[1] - fine[0]) + np.linalg.norm(fine[2] - fine[3])
    down = np.linalg.norm(fine[3] - fine[0]) + np.linalg.norm(fine[2] - fine[1])
    if oriented:
        cw, ch = size_mm
    else:
        cw, ch = (long_mm, short_mm) if across >= down else (short_mm, long_mm)
    obj = np.float32([(0, 0), (cw, 0), (cw, ch), (0, ch)])
    H = cv2.getPerspectiveTransform(fine.astype(np.float32), obj)
    return {"H": H.tolist(), "corners": 4, "ids": [id_base + i for i in range(4)], "corners_px": fine.tolist(),
            "reproj_mm": 0.0, "kind": kind, "size_mm": [long_mm, short_mm], "aspect": round(float(aspect), 3),
            "pointed_px": q.tolist(), "polarity": pol}


def id_card_from_points(gray: np.ndarray, pts_px) -> dict:
    """A plain card of bank-card size (ISO/IEC 7810 ID-1, 85.60 x 53.98 mm) held flat against the spines."""
    return rect_from_points(gray, pts_px, ID_CARD_MM, kind="id_card", min_long_px=ID_MIN_LONG_PX, what="card",
                            hint="hold it against books of a different colour, larger in view", id_base=2000)


def paper_from_points(gray: np.ndarray, pts_px, size_mm: tuple[float, float]) -> dict:
    """A sheet of paper of measured size (e.g. a notebook page) stuck flat on a wall; size_mm = (width, height) as
    it hangs (a page seen at an angle from across a room can look wider than tall, so its shape cannot tell)."""
    # on a wall seen from across the room at an angle the page's shape on screen varies a lot, and the plain wall
    # leaves few competing edges: a loose shape check, and the shape barely used to choose between lines
    return rect_from_points(gray, pts_px, size_mm, kind="paper", min_long_px=PAPER_MIN_LONG_PX, what="page",
                            hint="use a wall darker than the page, keep its edges straight", id_base=3000,
                            spread=(ID_ASPECT * 0.5, ID_ASPECT * 2.0), aspect_tol=1.0, aspect_weight=0.5, oriented=True,
                            outermost=True)


def make_wall_marker_png(path: str, dpi: int = 300) -> dict:
    """A4 page with one 180 mm ArUco marker (id 40) for whole-wall photos."""
    px_mm = dpi / 25.4
    page = np.full((int(297 * px_mm), int(210 * px_mm)), 255, np.uint8)
    side = int(WALL_MARKER_MM * px_mm)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), WALL_MARKER_ID, side, borderBits=1)
    ox, oy = (page.shape[1] - side) // 2, int(25 * px_mm)
    page[oy:oy + side, ox:ox + side] = marker
    for k, t in enumerate(["Library claim WALL marker - print at 100% with the scale card.",
                           f"The black square should be {WALL_MARKER_MM:.0f} mm wide.",
                           "Tape it flat on each wall at chest height, step back until the WHOLE",
                           "wall (floor to ceiling, corner to corner) is in view, hold still 2 s."]):
        cv2.putText(page, t, (ox, oy + side + int((18 + 8 * k) * px_mm)), cv2.FONT_HERSHEY_SIMPLEX, 1.25, 0, 3, cv2.LINE_AA)
    cv2.imwrite(path, page)
    return {"path": path, "marker_mm": WALL_MARKER_MM, "id": WALL_MARKER_ID}


def measure_box(M: np.ndarray, box_px, pose: str) -> dict:
    """Pixel box (x0, y0, x1, y1) on the plane, M = px -> mm. Height/thickness in cm by spine pose."""
    x0, y0, x1, y1 = box_px
    pts = np.float32([((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1), (x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)])
    q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), M).reshape(-1, 2)
    vertical = float(np.linalg.norm(q[0] - q[1])) / 10
    horizontal = float(np.linalg.norm(q[2] - q[3])) / 10
    if pose == "horizontal":                    # lying book: the visible spine runs left-right
        return {"spine_height_cm": round(horizontal, 1), "spine_thickness_cm": round(vertical, 1)}
    return {"spine_height_cm": round(vertical, 1), "spine_thickness_cm": round(horizontal, 1)}


def refine_x(img: np.ndarray, box_px, search_frac: float = 0.35) -> tuple[float, float]:
    """Move the left/right edges of an upright spine box to the strongest vertical image edges nearby
    (column-wise horizontal-gradient energy over the box's middle 60% height)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box_px]
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bw = max(2, x1 - x0)
    r = max(2, int(bw * search_frac))
    ya, yb = max(0, y0 + (y1 - y0) // 5), min(h, y1 - (y1 - y0) // 5)
    if yb - ya < 5:
        return float(x0), float(x1)
    gx = np.abs(cv2.Sobel(gray[ya:yb].astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)

    def best(c):
        lo, hi = max(0, c - r), min(w - 1, c + r)
        return float(lo + int(np.argmax(gx[lo:hi + 1]))) if hi > lo else float(c)
    nx0, nx1 = best(x0), best(x1)
    return (nx0, nx1) if nx1 - nx0 > 2 else (float(x0), float(x1))


def horizontal_spine_edges(gray: np.ndarray, box_px) -> tuple[float, float] | None:
    """Locate two long, nearly parallel edges crossing the spine near its middle.

    A tilted spine's axis-aligned detection includes background above and below.
    Return edge heights at the same x used by measure_box, in original image pixels.
    """
    x0, y0, x1, y1 = box_px
    width, height = x1 - x0, y1 - y0
    if width <= height or height < 3:
        return None
    h, w = gray.shape[:2]
    left, right = max(0, int(x0)), min(w, int(np.ceil(x1)))
    top, bottom = max(0, int(y0 - 0.4 * height)), min(h, int(np.ceil(y1 + 0.4 * height)))
    if right - left < 12 or bottom - top < 5:
        return None
    roi = gray[top:bottom, left:right]
    ratio = min(1.0, 640 / max(roi.shape))
    if min(roi.shape) * ratio < 5:
        return None
    if ratio < 1:
        roi = cv2.resize(roi, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    lines = cv2.createLineSegmentDetector().detect(roi)[0]
    if lines is None:
        return None
    cx = (x0 + x1) / 2
    edges = []
    for ax, ay, bx, by in lines.reshape(-1, 4) / ratio:
        span = abs(bx - ax)
        if span < 0.25 * width:
            continue
        slope = (by - ay) / (bx - ax)
        if abs(slope) > min(0.5, height / span):
            continue
        # A line far to one side can belong to an adjacent spine or a printed label.
        if not min(ax, bx) - 0.1 * width <= cx - left <= max(ax, bx) + 0.1 * width:
            continue
        edges.append((top + ay + slope * (cx - left - ax), slope, span))
    centre_y = (y0 + y1) / 2
    # The box can include a neighbour or the cover behind the spine. Prefer the
    # two consecutive boundaries around its centre. Group nearly coincident
    # segments so that a broken line can contribute its longest fragment.
    groups = []
    for edge in sorted(edges):
        if groups and edge[0] - groups[-1][0][0] <= max(2, height * 0.05):
            groups[-1].append(edge)
        else:
            groups.append([edge])
    for above, below in zip(groups, groups[1:]):
        upper, upper_slope, _ = max(above, key=lambda e: e[2])
        lower, lower_slope, _ = max(below, key=lambda e: e[2])
        if not upper <= centre_y <= lower:
            continue
        gap = lower - upper
        if gap < max(2, 0.2 * height) or abs(upper - y0) > 0.55 * height or abs(lower - y1) > 0.55 * height:
            continue
        # Reject edges that cross or diverge substantially along the spine.
        if abs(upper_slope - lower_slope) * width <= 0.5 * gap:
            return float(upper), float(lower)
    return None


def spine_profile_edges(gray, box_px):
    """Locate a pair of lengthwise boundaries even when spine lettering breaks a line into short segments."""
    x0, y0, x1, y1 = box_px
    length, thickness = x1 - x0, y1 - y0
    if length < 40 or thickness < 8 or thickness > length / 2:
        return None
    xs = np.linspace(x0 + .15 * length, x1 - .15 * length, 96, dtype=np.float32)
    ys = np.linspace(y0 - .25 * thickness, y1 + .25 * thickness, min(256, int(thickness * 1.5)), dtype=np.float32)
    xx = np.broadcast_to(xs, (len(ys), len(xs))).copy()
    best = np.zeros(len(ys))
    slopes = np.zeros(len(ys))
    mid = (x0 + x1) / 2
    offset = np.float32(max(2, .018 * thickness))
    for slope in np.linspace(-min(.15, thickness / length), min(.15, thickness / length), 21):
        yy = (ys[:, None] + slope * (xx - mid)).astype(np.float32)
        upper = cv2.remap(gray, xx, yy - offset, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        lower = cv2.remap(gray, xx, yy + offset, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        diff = lower.astype(np.float32) - upper
        # A material boundary maintains contrast, with the same sign along
        # most of the spine. Isolated letters and highlights do not.
        score = np.maximum(np.quantile(diff, .30, axis=1), -np.quantile(diff, .70, axis=1))
        better = score > best
        best[better], slopes[better] = score[better], slope
    peaks = []
    for i in np.argsort(best)[::-1]:
        if best[i] < 4:
            break
        if all(abs(ys[i] - ys[j]) > .09 * thickness for j in peaks):
            peaks.append(i)
    # Short strokes along the length locate the lettering. A broad detection
    # may contain an unlettered side cover as well as the narrower spine face.
    lettering = cv2.remap(gray, xx, np.broadcast_to(ys[:, None], xx.shape).copy(), cv2.INTER_LINEAR)
    energy = np.mean(np.clip(np.abs(np.diff(lettering.astype(float), axis=1)) - 8, 0, 60), axis=1)
    energy[(ys < y0 + .08 * thickness) | (ys > y1 - .08 * thickness)] = 0
    centre = ys[np.searchsorted(np.cumsum(energy), energy.sum() / 2)] if energy.sum() > 0 else (y0 + y1) / 2
    above = [i for i in peaks if ys[i] < centre - .025 * thickness]
    below = [i for i in peaks if ys[i] > centre + .025 * thickness]
    if not above or not below:
        return None
    a, b = max(above, key=lambda i: ys[i]), min(below, key=lambda i: ys[i])
    def consistent(i, j):
        gap = ys[j] - ys[i]
        return gap >= .3 * thickness and abs(slopes[i] - slopes[j]) * length <= .45 * gap
    if consistent(a, b):
        return float(ys[a]), float(ys[b])
    # A curved, glossy spine can have a bright ridge through its lettering.
    # Look outside the central 80% of the printed detail for parallel boundaries.
    if energy.sum() > 0:
        lo, hi = ys[np.searchsorted(np.cumsum(energy), energy.sum() * np.array([.1, .9]))]
        pairs = [(i, j) for i in above for j in below if ys[i] <= lo and ys[j] >= hi and consistent(i, j)]
        if pairs:
            a, b = min(pairs, key=lambda pair: ys[pair[1]] - ys[pair[0]])
            return float(ys[a]), float(ys[b])
    return None


def make_card_png(path: str, square_mm: float = NOMINAL_SQUARE_MM, dpi: int = 300) -> dict:
    """A4 page at `dpi` with the board, a 100 mm check line and printing/measuring instructions."""
    px_mm = dpi / 25.4
    page = np.full((int(297 * px_mm), int(210 * px_mm)), 255, np.uint8)
    b = board(square_mm)
    bw, bh = int(SQUARES_X * square_mm * px_mm), int(SQUARES_Y * square_mm * px_mm)
    img = b.generateImage((bw, bh), marginSize=0, borderBits=1)
    ox, oy = (page.shape[1] - bw) // 2, int(20 * px_mm)
    page[oy:oy + bh, ox:ox + bw] = img
    y = oy + bh + int(12 * px_mm)
    x0 = ox
    cv2.line(page, (x0, y), (x0 + int(100 * px_mm), y), 0, 3)
    for t in range(0, 101, 10):
        xt = x0 + int(t * px_mm)
        cv2.line(page, (xt, y - int((3 if t % 50 else 5) * px_mm)), (xt, y), 0, 2)
    lines = ["Library claim scale card - print at 100% ('Actual size'), no scaling.",
             f"Each black/white square should be {square_mm:.0f} mm. The line above is 100 mm.",
             "Measure one square edge with a ruler and enter it in the app (e.g. 29.6 mm).",
             "During the walk: hold the card FLAT against the spines for 2 seconds."]
    for k, t in enumerate(lines):
        cv2.putText(page, t, (x0, y + int((10 + 7 * k) * px_mm)), cv2.FONT_HERSHEY_SIMPLEX, 1.25, 0, 3, cv2.LINE_AA)
    cv2.imwrite(path, page)
    return {"path": path, "dpi": dpi, "square_mm": square_mm, "board_mm": [SQUARES_X * square_mm, SQUARES_Y * square_mm]}
