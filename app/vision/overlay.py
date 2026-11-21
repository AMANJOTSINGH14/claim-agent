"""Draw numbered spine boxes on an image so a person can check detections against the photo."""
from __future__ import annotations

import cv2
import numpy as np

from .spines import ShelfReading, to_pixels

COLOURS = {"legible": (60, 200, 60), "partial": (0, 200, 255), "illegible": (40, 40, 230)}  # BGR


def draw(image_bytes: bytes, reading: ShelfReading) -> bytes:
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    for i, s in enumerate(reading.spines, 1):
        x0, y0, x1, y1 = to_pixels(s.box_2d, w, h)
        colour = COLOURS.get(s.legibility.value, (255, 255, 255))
        cv2.rectangle(img, (x0, y0), (x1, y1), colour, 2)
        label = str(i)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(img, (x0, y0), (x0 + tw + 4, y0 + th + 6), colour, -1)
        cv2.putText(img, label, (x0 + 2, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()
