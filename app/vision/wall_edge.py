"""Find the ends of the back wall's ceiling seam in a photo with a confirmed ceiling point."""
import cv2
import numpy as np


def _pencil(offset, slope, weight, min_spread):
    """Fit segment slope as a function of position; parallel lines at infinity are valid."""
    best, mask = 0., None
    for i in range(len(slope)):
        for j in range(i):
            if abs(offset[i] - offset[j]) < min_spread:
                continue
            b = (slope[i] - slope[j]) / (offset[i] - offset[j])
            keep = abs(slope - (slope[i] + b * (offset - offset[i]))) < 0.009
            support = weight[keep].sum()
            if keep.sum() >= 4 and support > best:
                best, mask = support, keep
    if mask is None or best < 0.5 * weight.sum():
        return None
    return np.polyfit(offset[mask], slope[mask], 1, w=np.sqrt(weight[mask]))


def wall_plane(gray, ends, floor_point, ref):
    """Constrain a page calibration with vanishing directions from long architectural edges.

    A page can be only a tenth of the wall height. A few pixels of error at its
    corners otherwise produce large perspective errors at the floor and ceiling.
    The page still supplies all metric distances.
    """
    h, w = gray.shape
    scale = max(h, w)
    shape = (round(w * 1000 / scale), round(h * 1000 / scale))
    img = cv2.resize(gray, shape, interpolation=cv2.INTER_AREA)
    lines = cv2.createLineSegmentDetector().detect(img)[0]
    if lines is None:
        return None
    centre = np.array([w, h]) / 2
    a, b = ((lines.reshape(-1, 2, 2) / shape * [w, h] - centre) / scale).transpose(1, 0, 2)
    dx, dy = (b - a).T
    length = np.hypot(dx, dy)
    x, y = ((a + b) / 2).T
    tl, tr = (np.array(ends) - centre) / scale
    floor_y = (floor_point[0] / 1000 * h - centre[1]) / scale
    sel = (length > .04) & (abs(dx) < .3 * abs(dy))
    m = dx[sel] / dy[sel]
    vert = _pencil(x[sel] - m * y[sel], m, length[sel], .12)
    seam_slope = (tr[1] - tl[1]) / (tr[0] - tl[0])
    sel = ((length > .035) & (abs(dy - seam_slope * dx) < .18 * abs(dx)) &
           (x > tl[0]) & (x < tr[0]) & (y >= min(tl[1], tr[1]) - .005) & (y < floor_y))
    m = dy[sel] / dx[sel]
    horiz = _pencil(y[sel] - m * x[sel], m, length[sel], .12)
    if vert is None or horiz is None:
        return None
    p, q = np.linalg.solve([[vert[1], 1], [1, horiz[1]]], [vert[0], horiz[0]])
    normalize = np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, scale]]) / scale
    rectify = np.array([[1., 0, 0], [0, 1., 0], [p, q, 1.]]) @ normalize
    corners = np.array(ref["corners_px"], dtype=float)
    dest = cv2.perspectiveTransform(corners[None], np.array(ref["H"]))[0]
    src = cv2.perspectiveTransform(corners[None], rectify)[0]
    design = np.c_[src, np.ones(len(src))]
    affine = np.linalg.lstsq(design, dest, rcond=None)[0].T
    # Withhold this fit when the long lines and the measured page are incompatible.
    if np.max(np.linalg.norm(design @ affine.T - dest, axis=1)) > .035 * np.linalg.norm(np.ptp(dest, axis=0)):
        return None
    return np.vstack([affine, [0, 0, 1]]) @ rectify


def ceiling_ends(gray, point):
    """Return two original-image pixels only when a ceiling seam meets two receding edges.

    The known point selects the seam. A door lintel alone cannot supply these junctions.
    All distances below are pixels in the reduced working image or fractions of its width.
    """
    height, width = gray.shape
    ratio = min(1., 1000 / max(width, height))
    img = cv2.resize(gray, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    h, w = img.shape
    cy, cx = np.array(point) / 1000 * [h, w]
    detected = cv2.createLineSegmentDetector().detect(img)[0]
    if detected is None:
        return None
    segments = []
    for a, b in detected.reshape(-1, 2, 2):
        if a[0] > b[0]:
            a, b = b, a
        if b[0] - a[0] > 0.035 * w:
            slope = (b[1] - a[1]) / (b[0] - a[0])
            segments.append((a, b, slope, a[1] - slope * a[0]))
    seams = [(a, b, m, c) for a, b, m, c in segments if abs(m) < 0.35
             and a[0] <= cx <= b[0] and abs(m * cx + c - cy) < max(4, 0.008 * h)]
    if not seams:
        return None
    _, _, slope, intercept = max(seams, key=lambda s: s[1][0] - s[0][0])
    aligned = [(a[0], b[0]) for a, b, m, c in segments
               if max(abs(p[1] - slope * p[0] - intercept) for p in (a, b)) < 3]
    ends = []
    for side in (-1, 1):
        candidates = []
        for a, b, m, c in segments:
            if not 0.4 < -side * (m - slope) < 5:
                continue
            x = (intercept - c) / (m - slope)
            y = slope * x + intercept
            if not (4 < x < w - 4 and 4 < y < h - 4 and (x - cx) * side > 0.08 * w):
                continue
            inner = b if side == -1 else a
            distance = np.hypot(x - inner[0], y - inner[1])
            if distance > min(0.085 * w, np.linalg.norm(b - a)):
                continue
            past_corner = x + side * .045 * w
            if any(lo < past_corner < hi for lo, hi in aligned):
                continue
            # Require image contrast continuing into the junction on the receding seam.
            offsets = np.arange(2, 16) * side / np.hypot(1, m)
            xx = np.rint(x + offsets).astype(int)
            yy = np.rint(y + m * offsets).astype(int)
            if xx.min() < 2 or xx.max() >= w - 2 or yy.min() < 2 or yy.max() >= h - 2:
                continue
            if np.median(abs(img[yy, xx + 2].astype(float) - img[yy, xx - 2])) < 3:
                continue
            # Broken seam segments are common. Require observed support along the span.
            samples = np.linspace(x, cx, 50)
            covered = np.any([(samples >= lo - 4) & (samples <= hi + 4) for lo, hi in aligned], axis=0)
            if covered.mean() >= 0.8:
                candidates.append((distance, x, y))
        if not candidates:
            return None
        _, x, y = min(candidates)
        ends.append([float(x * width / w), float(y * height / h)])
    return ends
