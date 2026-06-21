"""Seatbelt non-compliance.

Same two-stage, fail-safe design as helmet: a fine-tuned model (models/seatbelt.pt with classes
seatbelt / no_seatbelt) is loaded if present and run on the WINDSHIELD region of each detected car
(the driver/front-passenger are only visible there). The windshield is the top band of the car box.

Seatbelt is the hardest of the seven (windshield glare/tint frequently hides the belt), so when the
model is absent OR the windshield crop is too dark/reflective to judge, we DO NOT guess — we emit a
review result so the orchestrator routes it to a human. This keeps the detector honest and the rest
of the pipeline fully functional even before the seatbelt model is trained.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from src.detect import Box, Detector


@dataclass
class SeatbeltResult:
    violated: bool
    needs_review: bool
    note: str
    box: Optional[tuple] = None     # windshield region (x1,y1,x2,y2) in full-frame coords


def _windshield(car_box: tuple, top_frac: float, bottom_frac: float) -> tuple:
    """The windshield is the upper band of a car's bounding box. Returns its frame coords."""
    x1, y1, x2, y2 = car_box
    h = y2 - y1
    return (x1, y1 + top_frac * h, x2, y1 + bottom_frac * h)


def detect(img: np.ndarray, boxes: List[Box], seatbelt_model: Optional[Detector],
           top_frac: float = 0.05, bottom_frac: float = 0.45,
           min_brightness: float = 35.0) -> List[SeatbeltResult]:
    cars = [b for b in boxes if b.cls in ("car", "truck", "bus")]
    if not cars:
        return []
    if seatbelt_model is None:
        # one review marker per car-bearing frame — honest about the missing model
        return [SeatbeltResult(False, True,
                               "seatbelt model unavailable — routed to review",
                               _windshield(cars[0].xyxy, top_frac, bottom_frac))]

    out: List[SeatbeltResult] = []
    H, W = img.shape[:2]
    NEG = ("without", "no_seatbelt", "no-seatbelt", "no seatbelt", "noseatbelt", "unbelted")
    for car in cars:
        wx1, wy1, wx2, wy2 = (int(v) for v in _windshield(car.xyxy, top_frac, bottom_frac))
        wx1, wy1 = max(0, wx1), max(0, wy1)
        wx2, wy2 = min(W, wx2), min(H, wy2)
        crop = img[wy1:wy2, wx1:wx2]
        if crop.size == 0:
            continue
        # glare/tint guard: if the windshield is too dark to judge, send to review, never guess
        if float(crop.mean()) < min_brightness:
            out.append(SeatbeltResult(False, True,
                                      "windshield too dark/reflective — routed to review",
                                      (wx1, wy1, wx2, wy2)))
            continue
        flagged = False
        for b in seatbelt_model.detect(crop):
            cls = b.cls.lower().strip()
            if any(m in cls for m in NEG) or cls == "no":
                out.append(SeatbeltResult(True, False, "driver not wearing seatbelt",
                                          (wx1, wy1, wx2, wy2)))
                flagged = True
                break
        if not flagged:
            out.append(SeatbeltResult(False, False, "seatbelt worn", (wx1, wy1, wx2, wy2)))
    return out
