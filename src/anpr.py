"""ANPR / License-plate recognition.

ANPR is the highest-risk component: one wrong character fines the wrong citizen. So the rule is
strict — if confidence is below threshold, we emit "unreadable plate" and route to review rather
than auto-issue a wrong number.

Two modes:
  - if a dedicated plate detector (models/plate.pt) exists -> crop + perspective de-skew -> OCR
  - else (laptop demo default) -> run OCR over the frame and keep tokens matching the Indian
    plate format. This works without a trained plate model.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from src.plate_match import PLATE_ALLOW, match_plate

_reader = None  # lazy global so EasyOCR loads once


def _get_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False)  # CPU
    return _reader


@dataclass
class PlateResult:
    text: str
    confidence: float
    readable: bool
    note: str = ""


def _normalize(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def deskew(crop: np.ndarray) -> np.ndarray:
    """Best-effort perspective correction for an angled plate using its largest quadrilateral."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return crop
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) != 4:
        return crop
    pts = approx.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1)
    rect = np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")
    (tl, tr, br, bl) = rect
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if w < 10 or h < 10:
        return crop
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(crop, M, (w, h))


def _prep_region(region: np.ndarray) -> np.ndarray:
    """Upscale a plate region so glyphs have enough resolution for the recognizer; cap the long
    side so CPU OCR stays fast, but never shrink below a floor that would erase the plate."""
    if not region.size:
        return region
    h, w = region.shape[:2]
    if h < 160:
        f = 160.0 / max(1, h)
        return cv2.resize(region, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    if max(h, w) > 1600:
        f = 1600.0 / max(h, w)
        return cv2.resize(region, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return region


def _ocr_best(reader, region: np.ndarray, min_char_conf: float) -> PlateResult:
    region = _prep_region(region)
    best = PlateResult("", 0.0, False, "no plate-like text found")
    if not region.size:
        return best
    for _, text, conf in reader.readtext(region, allowlist=PLATE_ALLOW):
        plate = match_plate(text)        # confusion-tolerant Indian-plate parse
        if plate and conf > best.confidence:
            readable = conf >= min_char_conf
            note = "" if readable else f"low OCR confidence ({conf:.2f}) — unreadable, route to review"
            best = PlateResult(plate, float(conf), readable, note)
    return best


def read_plate(img: np.ndarray, plate_regex: str, min_char_conf: float,
               plate_box: Optional[tuple] = None) -> PlateResult:
    """Read a plate. If a detector gave us a box, OCR just that. Otherwise localize plate-shaped
    regions with the model-free classical locator (Sobel + morphology + ratio checks) and OCR each
    candidate, with the whole image as a final fallback — keeping the highest-confidence valid read.
    """
    reader = _get_reader()
    regions = []
    if plate_box is not None:
        x1, y1, x2, y2 = (int(v) for v in plate_box)
        regions.append(deskew(img[y1:y2, x1:x2]))
    else:
        from src.plate_locate import PlateLocator
        for (cx1, cy1, cx2, cy2) in PlateLocator().locate(img)[:8]:
            regions.append(img[cy1:cy2, cx1:cx2])
        regions.append(img)              # whole-image fallback if no candidate reads

    best = PlateResult("", 0.0, False, "no plate-like text found")
    for region in regions:
        r = _ocr_best(reader, region, min_char_conf)
        if r.confidence > best.confidence:
            best = r
    return best
