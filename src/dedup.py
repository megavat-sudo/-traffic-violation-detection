"""Duplicate suppression — one vehicle = one challan.

The same vehicle can appear across many frames from one camera. Without dedup we would issue ten
challans for one offence. Key = (plate, violation_type, camera, time-bucket). Plate-less detections
fall back to a coarser key so they still don't spam, but are always review-routed anyway.
"""
from __future__ import annotations


class Deduper:
    def __init__(self, window_seconds: int = 120):
        self.window = window_seconds
        self._seen = {}  # key -> last epoch seconds

    def is_duplicate(self, plate: str, vtype: str, camera: str, epoch: float) -> bool:
        key = (plate or "UNKNOWN", vtype, camera)
        last = self._seen.get(key)
        self._seen[key] = epoch
        return last is not None and (epoch - last) < self.window
