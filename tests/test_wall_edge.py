"""Fixture: measure a wall from two ceiling junctions even when its foot corners are hidden."""
import cv2
import numpy as np
import pytest

from app.vision.wall_edge import ceiling_ends, wall_plane


def test_ceiling_junctions_and_independent_plane_fit():
    gray = np.full((600, 500), 160, np.uint8)
    cv2.fillPoly(gray, [np.int32([[0, 0], [500, 0], [405, 116], [95, 116]])], 100)
    cv2.rectangle(gray, (95, 117), (405, 550), 185, -1)
    for x in [110, 120, 140, 360, 380, 390]:
        cv2.line(gray, (x, 145), (x, 495), 75, 2)
    for y in [150, 180, 240, 305, 415, 480]:
        cv2.line(gray, (140, y), (360, y), 80, 2)
    ends = ceiling_ends(gray, [193, 500])
    assert ends is not None
    assert np.allclose(ends, [[95, 116], [405, 116]], atol=3)
    corners = np.float32([[220, 235], [252, 235], [252, 283], [220, 283]])
    ref = {"corners_px": corners.tolist(), "H": np.diag([5., 5., 1.]).tolist()}
    H = wall_plane(gray, ends, [900, 500], ref)
    assert H is not None
    pts = cv2.perspectiveTransform(np.array([ends]), H)[0]
    assert np.linalg.norm(pts[1] - pts[0]) == pytest.approx(1550, rel=.03)
    assert ceiling_ends(gray[:, 120:].copy(), [193, 340]) is None
    assert ceiling_ends(np.full_like(gray, 220), [193, 500]) is None
