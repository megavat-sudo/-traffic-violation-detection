"""Evidence generation — court-admissibility by design.

  - SHA-256 hash of the ORIGINAL frame, stored in metadata, so tampering is detectable.
  - UTC timestamp + camera/geo + model version recorded with every record.
  - Bystander faces auto-blurred (DPDP Act 2023). Uses OpenCV's bundled Haar cascade — no extra
    download. Faces inside a flagged violator's region are kept (they are the evidence).
"""
from __future__ import annotations
import hashlib
import json
import os
from typing import List, Optional

import cv2
import numpy as np

_FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def sha256_image(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    return hashlib.sha256(buf.tobytes()).hexdigest() if ok else ""


def blur_bystander_faces(img: np.ndarray, keep_regions: List[tuple]) -> np.ndarray:
    """Blur every detected face except those overlapping a violator region we must preserve."""
    out = img.copy()
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    for (fx, fy, fw, fh) in _FACE.detectMultiScale(gray, 1.1, 5):
        fcx, fcy = fx + fw / 2, fy + fh / 2
        keep = any(x1 <= fcx <= x2 and y1 <= fcy <= y2 for (x1, y1, x2, y2) in keep_regions)
        if keep:
            continue
        roi = out[fy:fy + fh, fx:fx + fw]
        out[fy:fy + fh, fx:fx + fw] = cv2.GaussianBlur(roi, (0, 0), 12)
    return out


def annotate(img: np.ndarray, findings: List[dict]) -> np.ndarray:
    out = img.copy()
    for f in findings:
        if not f.get("box"):
            continue
        x1, y1, x2, y2 = (int(v) for v in f["box"])
        color = (0, 0, 255) if f.get("violated") else (0, 165, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f.get("label", "")
        cv2.putText(out, label, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return out


def save_record(evidence_dir: str, record: dict, annotated: np.ndarray) -> str:
    os.makedirs(evidence_dir, exist_ok=True)
    rid = record["record_id"]
    cv2.imwrite(os.path.join(evidence_dir, f"{rid}.jpg"), annotated)
    with open(os.path.join(evidence_dir, f"{rid}.json"), "w") as fh:
        json.dump(record, fh, indent=2)
    return rid
