"""Image quality gate + enhancement.

The brief asks for robustness to low light, rain, shadow, and motion blur. The honest
engineering stance: *enhance what we can, and refuse to guess on what we can't*. A frame
that fails the quality gate is rejected rather than fed to the model to produce a
low-confidence (and legally dangerous) guess.
"""
from __future__ import annotations
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class QualityReport:
    usable: bool
    blur_var: float
    brightness: float
    reason: str = ""


def assess_quality(img: np.ndarray, min_blur_var: float, min_brightness: float) -> QualityReport:
    """Reject frames too blurry to analyze. Brightness only triggers enhancement, not rejection."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    if blur_var < min_blur_var:
        return QualityReport(False, blur_var, brightness,
                             f"motion blur too high (sharpness {blur_var:.1f} < {min_blur_var})")
    return QualityReport(True, blur_var, brightness)


def enhance(img: np.ndarray, brightness: float, min_brightness: float, clahe_clip: float) -> np.ndarray:
    """CLAHE on the luma channel for low-light/shadow. Non-destructive to the stored original
    (the caller keeps the raw frame for evidence). We deliberately avoid heavy denoising
    (fastNlMeans) here — it costs ~1-2s/image and barely helps detection; a light bilateral
    filter is applied only to low-light frames where CLAHE amplifies noise."""
    if brightness >= min_brightness:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    l = clahe.apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.bilateralFilter(out, 5, 50, 50)
