"""Align two photos of a roughly planar scene (a shelf front, the spine side of a stack).

ORB keypoints + ratio-test matching + RANSAC homography. A weak alignment is rejected rather than
trusted: too few inliers, a low inlier ratio, or a degenerate warp (flipped, extreme scale/shear).
Coordinates are pixels of the ORIGINAL images; features are computed on a downscaled copy.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORK_SIDE = 1000          # long side of the image used for features
MIN_INLIERS = 25
MIN_INLIER_RATIO = 0.25


@dataclass
class Alignment:
    ok: bool
    H: np.ndarray | None          # maps points of image B (original pixels) into image A (original pixels)
    inliers: int
    ratio: float
    reason: str = ""


def _prep(img: np.ndarray, exclude=None):
    """`exclude`: polygons (pixel points) whose features must not drive the alignment (e.g. the scale card,
    which is not necessarily on the shelf plane and would otherwise dominate the matches)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = WORK_SIDE / max(gray.shape)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    s = min(s, 1.0)
    mask = None
    if exclude:
        mask = np.full(small.shape, 255, np.uint8)
        for poly in exclude:
            cv2.fillPoly(mask, [np.round(np.float32(poly) * s).astype(np.int32)], 0)
    orb = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=8, fastThreshold=12)
    kp, des = orb.detectAndCompute(small, mask)
    pts = np.float32([k.pt for k in kp]) / s if kp else np.zeros((0, 2), np.float32)
    return pts, des


def decode(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def align(img_a: np.ndarray, img_b: np.ndarray, exclude_a=None, exclude_b=None) -> Alignment:
    pa, da = _prep(img_a, exclude_a)
    pb, db = _prep(img_b, exclude_b)
    if da is None or db is None or len(pa) < MIN_INLIERS or len(pb) < MIN_INLIERS:
        return Alignment(False, None, 0, 0.0, "too few features")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(db, da, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return Alignment(False, None, len(good), 0.0, "too few matches")
    src = np.float32([pb[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([pa[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    if H is None:
        return Alignment(False, None, 0, 0.0, "no homography")
    inl = int(mask.sum())
    ratio = inl / len(good)
    if inl < MIN_INLIERS or ratio < MIN_INLIER_RATIO:
        return Alignment(False, H, inl, ratio, "weak alignment")
    # Reject degenerate warps: orientation flip, extreme scale or perspective. Scale is judged relative to
    # the two images' resolutions, so a 640 px live frame may map onto a 1920 px photo (area ratio ~9) —
    # an absolute limit rejected exactly that case (2026-11-19). The area limits (0.1-10, about 3.2x closer or
    # farther) let a user step in to read small spines: at the earlier 0.2-5 limit a photo 2.3x closer did not join
    # the shelf and its books were counted twice (tests/test_tracking.py, 2026-11-19).
    a = H[:2, :2] / H[2, 2]
    res = (max(img_a.shape[:2]) / max(img_b.shape[:2])) ** 2
    det = float(np.linalg.det(a)) / res
    persp = max(abs(H[2, 0] / H[2, 2]), abs(H[2, 1] / H[2, 2])) * max(img_b.shape[:2])
    if det <= 0.1 or det > 10.0 or persp > 2.0:
        return Alignment(False, H, inl, ratio, "degenerate warp")
    return Alignment(True, H, inl, ratio)


def warp_points(H: np.ndarray, pts) -> np.ndarray:
    p = np.float32(pts).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def warp_box(H: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Pixel box (x0, y0, x1, y1) in B → bounding box of its warped corners in A."""
    x0, y0, x1, y1 = box
    q = warp_points(H, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def overlap_fraction(H: np.ndarray, shape_b, shape_a) -> float:
    """Fraction of image B's area that lands inside image A after warping."""
    # Rasterised on a small grid: cv2.intersectConvexConvex returned 0.21 for two IDENTICAL frames
    # (coincident edges), found by a regression test on 2026-11-19.
    hb, wb = shape_b[:2]
    ha, wa = shape_a[:2]
    corners = warp_points(H, [(0, 0), (wb, 0), (wb, hb), (0, hb)])
    area_b = abs(cv2.contourArea(corners.astype(np.float32)))
    if area_b <= 0:
        return 0.0
    s = 400.0 / max(ha, wa)
    mask = np.zeros((int(round(ha * s)) + 1, int(round(wa * s)) + 1), np.uint8)
    cv2.fillPoly(mask, [np.round(corners * s).astype(np.int32)], 1)
    inside = float(mask[: int(round(ha * s)), : int(round(wa * s))].sum()) / (s * s)
    return min(1.0, inside / area_b)


def changed_share(H: np.ndarray, img_b: np.ndarray, img_a: np.ndarray, side: int = 480, level: float = 30.0) -> float:
    """Share of photo B (within the part A also shows) that clearly differs from A warped onto it: a hand or
    a card arrived or left. Brightness is normalised (auto-exposure), thin misalignment lines are removed by an
    opening, and changed blobs of at least 0.2% of the view are added up (a card's printed stripe can split it)."""
    def small(img, s):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sb, sa = side / max(img_b.shape[:2]), side / max(img_a.shape[:2])
    b, a = small(img_b, sb), small(img_a, sa)
    M = np.diag([sa, sa, 1.0]) @ H @ np.linalg.inv(np.diag([sb, sb, 1.0]))      # small B -> small A
    size = (b.shape[1], b.shape[0])
    warped = cv2.warpPerspective(a, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    valid = cv2.warpPerspective(np.full(a.shape, 255, np.uint8), M, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
    if valid.sum() < 0.3 * b.size:
        return 0.0
    bb = cv2.GaussianBlur(b, (7, 7), 0).astype(np.float32)
    ww = cv2.GaussianBlur(warped, (7, 7), 0).astype(np.float32)
    bb -= np.median(bb[valid])
    ww -= np.median(ww[valid])
    diff = ((np.abs(bb - ww) > level) & valid).astype(np.uint8) * 255
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(diff)
    if n <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64) / float(valid.sum())
    return float(areas[areas >= 0.002].sum())


def magnification(H: np.ndarray, shape_b, shape_a) -> float:
    """How much closer image B shows the scene than image A (linear; 2.0 = twice as close, 1.0 = same distance),
    judged by the area B's frame covers once warped into A, relative to the two images' resolutions."""
    hb, wb = shape_b[:2]
    ha, wa = shape_a[:2]
    warped = abs(cv2.contourArea(warp_points(H, [(0, 0), (wb, 0), (wb, hb), (0, hb)]).astype(np.float32)))
    if warped <= 0:
        return 0.0
    res = (max(ha, wa) / max(hb, wb)) ** 2
    return float(np.sqrt(hb * wb * res / warped))
