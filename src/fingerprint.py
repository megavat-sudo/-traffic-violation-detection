"""Vehicle fingerprint — a SOFT identity for when the plate isn't readable.

Reality check: if the camera never captured the plate (side angle, occlusion, glare, dirt), no
algorithm can read it. Instead we extract attributes that (a) let a human reviewer match the
vehicle to RTO records, (b) deduplicate the same vehicle across photos, and (c) narrow candidates.

This is NOT a legal identity — a fingerprinted violation is always routed to human review, never
auto-issued. It is the honest fallback the tracking article relies on (identity != plate).
"""
from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Fingerprint:
    vtype: str
    color: str
    view: str        # "side" | "front/rear" | "angled" — based on box aspect ratio
    box: tuple

    def describe(self) -> str:
        return f"{self.color} {self.vtype} ({self.view} view)"


# coarse HSV -> color-name map (median hue, sat, val of the vehicle body)
def _color_name(h: float, s: float, v: float) -> str:
    if v < 50:
        return "black"
    if s < 40:
        if v > 180:
            return "white"
        if v > 90:
            return "silver/grey"
        return "dark grey"
    if h < 10 or h >= 160:
        return "red"
    if h < 25:
        return "orange/brown"
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    return "purple"


def fingerprint(img: np.ndarray, vtype: str, box: tuple) -> Fingerprint:
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    # sample the central body region (avoid windows/wheels/background at the edges)
    cx1, cy1 = x1 + int(0.2 * w), y1 + int(0.35 * h)
    cx2, cy2 = x2 - int(0.2 * w), y2 - int(0.2 * h)
    crop = img[max(0, cy1):cy2, max(0, cx1):cx2]
    if crop.size == 0:
        crop = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    mh, ms, mv = (float(np.median(hsv[:, i])) for i in range(3))
    color = _color_name(mh, ms, mv)

    aspect = w / float(h)
    view = "side" if aspect >= 1.6 else "front/rear" if aspect <= 1.1 else "angled"
    return Fingerprint(vtype, color, view, box)
