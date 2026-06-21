"""Model-free license-plate localization (classical CV).

When the trained detector (models/plate.pt) finds nothing — common on low-res / unusual footage —
we fall back to this. It finds plate-shaped regions purely from image structure: vertical-edge
density (plate text = dense vertical strokes) amplified by a wide morphological close, then filters
the resulting blobs by aspect ratio, area and tilt angle. Adapted from the standard Sobel+morph
LPR technique; returns candidate boxes for the OCR stage to read (recognition stays with EasyOCR +
the Indian-plate matcher, so no character-CNN / TensorFlow dependency).
"""
from __future__ import annotations
from typing import List, Tuple

import cv2
import numpy as np


class PlateLocator:
    def __init__(self, min_area_frac: float = 0.0008, max_area_frac: float = 0.25,
                 ratio_min: float = 2.0, ratio_max: float = 7.0, max_angle: float = 20.0):
        # area bounds are fractions of the input image, so the same locator works on a full frame
        # or a tight vehicle crop without hand-tuned absolute pixel areas.
        self.min_area_frac = min_area_frac
        self.max_area_frac = max_area_frac
        self.ratio_min = ratio_min
        self.ratio_max = ratio_max
        self.max_angle = max_angle
        self.element = cv2.getStructuringElement(cv2.MORPH_RECT, (22, 3))

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(img, (7, 7), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)        # vertical edges
        _, thresh = cv2.threshold(sobelx, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        morphed = thresh.copy()
        cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self.element, dst=morphed)  # join strokes
        return morphed

    def _ratio_ok(self, area: float, w: float, h: float, img_area: float) -> bool:
        if h == 0 or w == 0:
            return False
        ratio = max(w / h, h / w)
        if not (self.ratio_min <= ratio <= self.ratio_max):
            return False
        return self.min_area_frac * img_area <= area <= self.max_area_frac * img_area

    def _angle_ok(self, rect) -> bool:
        (_, _), (w, h), ang = rect
        angle = -ang if w > h else 90 + ang
        return abs(angle) <= self.max_angle

    def locate(self, img: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Return candidate plate boxes (x1, y1, x2, y2), most plate-like (largest) first."""
        if img is None or img.size == 0:
            return []
        img_area = float(img.shape[0] * img.shape[1])
        contours, _ = cv2.findContours(self._preprocess(img), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        cands = []
        for c in contours:
            rect = cv2.minAreaRect(c)
            (rw, rh) = rect[1]
            if not self._angle_ok(rect):
                continue
            if not self._ratio_ok(rw * rh, rw, rh, img_area):
                continue
            x, y, w, h = cv2.boundingRect(c)
            cands.append((x, y, x + w, y + h, w * h))
        cands.sort(key=lambda b: b[4], reverse=True)   # biggest plausible plate first
        return [(x1, y1, x2, y2) for (x1, y1, x2, y2, _) in cands]
