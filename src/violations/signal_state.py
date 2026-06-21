"""Traffic-signal state — the prerequisite for red-light and stop-line violations.

The COCO detector already yields a "traffic light" class. For each detected light we classify the
illuminated colour by HSV masking (red / yellow / green) and pick the colour with the strongest
bright-pixel response. The overall scene state is the most severe confident reading (red > yellow >
green), because a red anywhere governing the lane is what makes a crossing a violation.

No model is faked: if no traffic light is visible (or none reads confidently), state is "unknown"
and the dependent violations are simply not evaluated — never guessed.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.detect import Box


@dataclass
class SignalState:
    state: str            # "red" | "yellow" | "green" | "unknown"
    confidence: float     # fraction of the light crop lit in the winning colour
    light_box: Optional[tuple] = None


# HSV ranges (OpenCV H is 0–179). Red wraps the hue circle, so it needs two bands.
_RANGES = {
    "red": [((0, 90, 90), (10, 255, 255)), ((170, 90, 90), (179, 255, 255))],
    "yellow": [((18, 90, 90), (35, 255, 255))],
    "green": [((40, 60, 60), (90, 255, 255))],
}
_SEVERITY = {"red": 3, "yellow": 2, "green": 1, "unknown": 0}


def _classify_one(crop: np.ndarray, min_lit: float) -> Tuple[str, float]:
    """Classify the LIT lamp, not the whole box. A traffic-light bbox is mostly dark housing/sky,
    so averaging over it drowns out the small bright lamp. We isolate the brightest, saturated
    pixels (the lit bulb) and take the majority hue among them; red wraps the hue circle."""
    if crop.size == 0:
        return "unknown", 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # the lit lamp = the brightest ~8% of pixels that are also coloured (not white glare/sky)
    vthr = max(120.0, float(np.percentile(V, 92)))
    lit = (V >= vthr) & (S >= 60)
    n = int(lit.sum())
    if n < 6:
        return "unknown", 0.0
    hb = H[lit]
    counts = {
        "red": int(((hb <= 10) | (hb >= 165)).sum()),
        "yellow": int(((hb >= 16) & (hb <= 38)).sum()),
        "green": int(((hb >= 40) & (hb <= 95)).sum()),
    }
    colour = max(counts, key=counts.get)
    conf = counts[colour] / max(1, n)
    if counts[colour] < 6 or conf < 0.34:
        return "unknown", round(conf, 3)
    return colour, round(conf, 3)


def detect(img: np.ndarray, boxes: List[Box], min_lit: float = 0.02) -> SignalState:
    lights = [b for b in boxes if b.cls.lower().replace("_", " ") == "traffic light"]
    if not lights:
        return SignalState("unknown", 0.0)
    readings: List[SignalState] = []
    H, W = img.shape[:2]
    for b in lights:
        x1, y1, x2, y2 = (int(v) for v in b.xyxy)
        crop = img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
        colour, frac = _classify_one(crop, min_lit)
        readings.append(SignalState(colour, frac, b.xyxy))
    # most severe confident reading governs the scene (a red light beats a green one)
    readings.sort(key=lambda s: (_SEVERITY[s.state], s.confidence), reverse=True)
    return readings[0]
