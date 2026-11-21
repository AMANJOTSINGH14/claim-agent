"""Synthetic shelf scenes with KNOWN sizes, for testing scale and measurement (label: synthetic, never real accuracy).

A plane (2 px per mm) holds the printed card and a row of spines of known width/height; it is warped into
a "photo" by a camera homography. The card can be placed off the shelf plane (it then moves differently
between two views: parallax). Readings are the warped spine boxes plus box noise, like a model's boxes.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.vision import scale

PX_MM = 2.0
PLANE_MM = (800, 380)                       # width, height of the shelf front
CARD_AT_MM = (20, 60)


def plane_canvas(seed: int = 3):
    rng = np.random.default_rng(seed)
    w, h = int(PLANE_MM[0] * PX_MM), int(PLANE_MM[1] * PX_MM)
    img = np.full((h, w, 3), (60, 90, 130), np.uint8)                       # wood
    img += rng.integers(0, 12, img.shape, dtype=np.uint8)
    books, x = [], 200.0
    while x < PLANE_MM[0] - 70:
        bw, bh = float(rng.uniform(15, 55)), float(rng.uniform(170, 300))
        x0, y1 = x, 360.0
        color = tuple(int(c) for c in rng.integers(40, 230, 3))
        p0, p1 = (int(x0 * PX_MM), int((y1 - bh) * PX_MM)), (int((x0 + bw) * PX_MM), int(y1 * PX_MM))
        cv2.rectangle(img, p0, p1, color, -1)
        for k in range(int(rng.integers(3, 7))):                            # printed-text texture for features
            yy = int(rng.uniform(p0[1] + 20, p1[1] - 20))
            cv2.putText(img, chr(65 + int(rng.integers(0, 26))) * 2, (p0[0] + 3, yy), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, tuple(255 - c for c in color), 1)
        books.append({"x0": x0, "y0": y1 - bh, "x1": x0 + bw, "y1": y1, "w_mm": bw, "h_mm": bh})
        x += bw + float(rng.uniform(1.0, 3.0))
    return img, books


def card_image():
    b = scale.board()
    return b.generateImage((int(150 * PX_MM), int(210 * PX_MM)), marginSize=0, borderBits=1)


def id_card_image(px_mm: float = 10.0, seed: int = 5):
    """The plain back of a bank-card-size card (85.6 x 54.0 mm, rounded corners): light plastic, a dark stripe,
    printed lines and a barcode. Returns (BGR image, mask of the rounded outline)."""
    rng = np.random.default_rng(seed)
    w, h = int(round(scale.ID_CARD_MM[0] * px_mm)), int(round(scale.ID_CARD_MM[1] * px_mm))
    img = np.full((h, w, 3), (228, 232, 236), np.uint8)
    cv2.rectangle(img, (0, int(5 * px_mm)), (w, int(17 * px_mm)), (40, 40, 45), -1)            # magnetic stripe
    for k in range(4):
        y = int((24 + 6 * k) * px_mm)
        cv2.putText(img, "UNIVERSITY PROPERTY RETURN IF FOUND"[: 12 + 6 * k], (int(6 * px_mm), y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.09 * px_mm, (60, 60, 60), max(1, int(px_mm / 8)))
    x = int(55 * px_mm)
    while x < int(80 * px_mm):                                                              # barcode
        bw = int(rng.integers(1, 4) * px_mm / 5) + 1
        cv2.rectangle(img, (x, int(40 * px_mm)), (x + bw, int(50 * px_mm)), (20, 20, 20), -1)
        x += bw + int(rng.integers(1, 4) * px_mm / 5) + 1
    mask = np.zeros((h, w), np.uint8)
    r = int(3.18 * px_mm)
    cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    return img, mask


def put_id_card(photo_bgr: np.ndarray, quad, finger: bool = True, blur: float = 0.8) -> np.ndarray:
    """Composite the card so its outer (sharp-cornered) rectangle lands on `quad` (TL, TR, BR, BL pixels),
    optionally with a fingertip pressing its middle that comes in across the bottom edge."""
    card, mask = id_card_image()
    h, w = mask.shape
    M = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(quad))
    size = (photo_bgr.shape[1], photo_bgr.shape[0])
    warped, m = cv2.warpPerspective(card, M, size), cv2.warpPerspective(mask, M, size)
    out = photo_bgr.copy()
    out[m > 127] = warped[m > 127]
    if finger:
        q = np.float32(quad)
        centre, bottom = q.mean(axis=0), (q[2] + q[3]) / 2
        width = 0.2 * float(np.linalg.norm(q[1] - q[0]))
        tip = centre + (bottom - centre) * 0.1
        cv2.line(out, tuple(int(v) for v in tip), tuple(int(v) for v in bottom + (bottom - centre) * 1.5),
                 (120, 150, 200), int(width))
        cv2.circle(out, tuple(int(v) for v in tip), int(width / 2), (120, 150, 200), -1)
    return cv2.GaussianBlur(out, (0, 0), blur) if blur else out


def camera(oblique: float = 0.0, shift_px: float = 0.0, size=(1600, 900)):
    """Homography from plane pixels to photo pixels. `oblique` tilts the right side away (0..0.35)."""
    w, h = PLANE_MM[0] * PX_MM, PLANE_MM[1] * PX_MM
    W, H = size
    src = np.float32([(0, 0), (w, 0), (w, h), (0, h)])
    m = 60
    dst = np.float32([(m + shift_px, m), (W - m + shift_px, m + oblique * H), (W - m + shift_px, H - m - oblique * H), (m + shift_px, H - m)])
    return cv2.getPerspectiveTransform(src, dst)


ID_CARD_AT_MM = (300, 160)                  # a plain card pressed flat against the spines


def id_card_quad(Hcam: np.ndarray) -> np.ndarray:
    """Photo pixels (TL, TR, BR, BL) of the plain card's outer rectangle on the shelf plane."""
    x, y = ID_CARD_AT_MM
    w, h = scale.ID_CARD_MM
    pts = np.float32([(x, y), (x + w, y), (x + w, y + h), (x, y + h)]) * PX_MM
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Hcam).reshape(-1, 2)


def photo(Hcam: np.ndarray, card_offset_mm=(0.0, 0.0), size=(1600, 900), plane=None, card: str = "charuco"):
    """Render: the shelf plane through Hcam, plus the card (on the plane, or shifted by card_offset_mm to
    imitate a card held off the plane, which shifts differently per view). card="id": a plain bank-card-size
    card pressed on the spines with a fingertip instead of the printed card."""
    canvas, books = plane if plane is not None else plane_canvas()
    img = cv2.warpPerspective(canvas, Hcam, size, borderValue=(30, 30, 30))
    if card == "id":
        return put_id_card(img, id_card_quad(Hcam)), books
    card = cv2.cvtColor(card_image(), cv2.COLOR_GRAY2BGR)
    T = np.array([[1, 0, (CARD_AT_MM[0] + card_offset_mm[0]) * PX_MM], [0, 1, (CARD_AT_MM[1] + card_offset_mm[1]) * PX_MM], [0, 0, 1]])
    Hc = Hcam @ T
    warped = cv2.warpPerspective(card, Hc, size)
    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), Hc, size)
    img[mask > 0] = warped[mask > 0]
    return img, books


def readings(Hcam: np.ndarray, books: list[dict], size=(1600, 900), noise_px: float = 6.0, seed: int = 1):
    """Model-like boxes (box_2d, 0-1000) for each spine: bounding box of the warped rectangle + noise."""
    rng = np.random.default_rng(seed)
    W, H = size
    out = []
    for i, b in enumerate(books):
        pts = np.float32([(b["x0"], b["y0"]), (b["x1"], b["y0"]), (b["x1"], b["y1"]), (b["x0"], b["y1"])]) * PX_MM
        q = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), Hcam).reshape(-1, 2)
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        x0, x1 = x0 + rng.normal(0, noise_px), x1 + rng.normal(0, noise_px)
        y0, y1 = y0 + rng.normal(0, noise_px), y1 + rng.normal(0, noise_px)
        if x1 <= 0 or x0 >= W:
            continue
        out.append({"box_2d": [round(y0 / H * 1000), round(max(0, x0) / W * 1000), round(y1 / H * 1000), round(min(W, x1) / W * 1000)],
                    "pose": "upright", "legibility": "legible", "visible_text": f"Book {i}", "confidence": 0.9,
                    "text_verified": True, "truth_index": i})
    return out
