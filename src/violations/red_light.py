"""Red-light and stop-line violations — context violations gated on signal state + a stop-line.

These are NOT decidable from a vehicle alone; they need (a) the signal to be RED and (b) a stop-line.
Given both, the vehicle's position relative to the line decides which violation, if any:

    stop-line  ──────────────────────────  (y = stop_line_frac * frame_height)
      • vehicle fully behind the line          -> compliant
      • vehicle NOSED past the line (bottom edge over it, centre still behind)  -> stop_line
      • vehicle CENTRE past the line (entered the intersection)                 -> red_light

Both route to human review by design (context violations are never auto-issued). The stop-line
position is a per-camera calibration value (config: red_light.stop_line_frac); a sensible default is
provided, and the line is drawn on the evidence image so a reviewer sees exactly what was judged.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

from src.detect import Box

VEHICLE = ("car", "motorcycle", "bus", "truck")


@dataclass
class CrossingResult:
    vtype: str            # "red_light" | "stop_line"
    violated: bool
    confidence: float
    note: str
    box: tuple


def detect(boxes: List[Box], signal_state: str, signal_conf: float,
           frame_h: int, stop_line_frac: float = 0.55) -> List[CrossingResult]:
    """Only evaluated when the signal reads red. Returns one result per offending vehicle."""
    if signal_state != "red":
        return []
    line_y = stop_line_frac * frame_h
    out: List[CrossingResult] = []
    for b in boxes:
        if b.cls not in VEHICLE:
            continue
        _, y1, _, y2 = b.xyxy
        bottom = y2
        centre_y = (y1 + y2) / 2.0
        if centre_y > line_y:
            out.append(CrossingResult(
                "red_light", True, min(b.conf, signal_conf + 0.5),
                "vehicle crossed the stop-line into the intersection on a red signal", b.xyxy))
        elif bottom > line_y:
            out.append(CrossingResult(
                "stop_line", True, min(b.conf, signal_conf + 0.5),
                "vehicle stopped past the stop-line on a red signal", b.xyxy))
    return out
