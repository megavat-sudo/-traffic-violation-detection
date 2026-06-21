"""Triple-riding detection — fully functional on COCO-pretrained YOLO.

Logic: associate each detected *person* to a *motorcycle* by box overlap/proximity, then count
riders per bike. >= min_riders is a violation. Edge cases handled:
  - person standing *near* but not *on* the bike  -> association requires real overlap
  - small child as 3rd rider                      -> height heuristic flags "possible child" -> review
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List

from src.detect import Box, COCO_PERSON, COCO_MOTORCYCLE, iou


@dataclass
class TripleRidingResult:
    violated: bool
    rider_count: int
    motorcycle: Box
    riders: List[Box]
    needs_review: bool = False
    note: str = ""


def _associate_riders(moto: Box, persons: List[Box]) -> List[Box]:
    """A person counts as a rider when they are astride the bike — two conditions:

      1. horizontal centre sits over the motorcycle frame (±15% width) — pedestrians beside the
         bike, or a rider on the next bike, fail this;
      2. their body vertically OVERLAPS the bike box — riders sit on AND above the seat, so their
         box spans into the bike's vertical extent. This (not box-bottom-inside-the-band) is what
         catches the stacked rear/third rider, whose feet are occluded and whose box bottom rides
         high. A person entirely in the foreground (below the bike) or background (above it) fails.

    We deliberately do NOT require a high IoU: a tall, upright rider overlaps a short bike box only
    slightly, so an IoU floor silently dropped real third riders -> missed 'triple riding'.
    """
    riders = []
    mx1, my1, mx2, my2 = moto.xyxy
    mw, mh = mx2 - mx1, my2 - my1
    for p in persons:
        px1, py1, px2, py2 = p.xyxy
        pcx = (px1 + px2) / 2.0
        on_bike_x = mx1 - 0.15 * mw <= pcx <= mx2 + 0.15 * mw
        vert_overlap = py2 >= my1 - 0.10 * mh and py1 <= my2 + 0.10 * mh
        if on_bike_x and vert_overlap:
            riders.append(p)
    return riders


def detect(boxes: List[Box], min_riders: int, child_height_ratio: float) -> List[TripleRidingResult]:
    persons = [b for b in boxes if b.cls == "person"]
    motos = [b for b in boxes if b.cls == "motorcycle"]
    results: List[TripleRidingResult] = []
    for moto in motos:
        riders = _associate_riders(moto, persons)
        count = len(riders)
        if count < min_riders:
            continue
        # child heuristic: if the shortest "rider" is much smaller than the tallest, flag for review
        heights = sorted(r.height for r in riders)
        needs_review = bool(heights and heights[0] < child_height_ratio * heights[-1])
        note = "possible child among riders — verify before issuing" if needs_review else ""
        results.append(TripleRidingResult(True, count, moto, riders, needs_review, note))
    return results
