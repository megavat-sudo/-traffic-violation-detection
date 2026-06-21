"""Detection layer — a thin wrapper over Ultralytics YOLO.

The base detector is COCO-pretrained (auto-downloads on first run), which already gives us
person / motorcycle / car / bus / truck — enough for triple-riding out of the box. Helmet uses
a separately fine-tuned model loaded on demand; if absent, the pipeline degrades gracefully.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from ultralytics import YOLO

# COCO class ids we care about
COCO_PERSON = 0
COCO_MOTORCYCLE = 3
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class Box:
    cls: str
    conf: float
    xyxy: tuple  # (x1, y1, x2, y2)

    @property
    def height(self) -> float:
        return self.xyxy[3] - self.xyxy[1]

    @property
    def center(self) -> tuple:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2)


def iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


class Detector:
    def __init__(self, weights: str, conf: float):
        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, img: np.ndarray) -> List[Box]:
        res = self.model.predict(img, conf=self.conf, verbose=False)[0]
        names = res.names
        out: List[Box] = []
        for b in res.boxes:
            cid = int(b.cls[0])
            out.append(Box(names.get(cid, str(cid)), float(b.conf[0]),
                           tuple(float(v) for v in b.xyxy[0])))
        return out


def load_optional(weights: str, conf: float) -> Optional[Detector]:
    """Load a fine-tuned model if its weights exist; otherwise return None so callers
    can route affected violations to human review instead of crashing."""
    import os
    if weights and os.path.exists(weights):
        return Detector(weights, conf)
    return None
