"""Helmet non-compliance.

Two-stage by design: a fine-tuned helmet model (models/helmet.pt with classes
helmet / no_helmet / turban) is loaded if present. The `turban` class is critical — Sikh riders
are legally exempt and must NEVER be flagged.

If the helmet model is absent (e.g. before Day-2 fine-tuning), we DO NOT guess. We emit a
"model_unavailable" result so the orchestrator routes helmet decisions to human review, keeping
the rest of the pipeline (triple-riding, ANPR) fully functional for the demo.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from src.detect import Box, Detector


@dataclass
class HelmetResult:
    violated: bool
    needs_review: bool
    note: str
    head_box: Optional[Box] = None


def detect(img: np.ndarray, helmet_model: Optional[Detector]) -> List[HelmetResult]:
    if helmet_model is None:
        return [HelmetResult(False, True, "helmet model unavailable — routed to review")]
    out: List[HelmetResult] = []
    # Negative markers cover the common class namings across helmet models:
    #   "no_helmet", "no-helmet", "no helmet", "nohelmet", "without helmet", "without_helmet".
    # IMPORTANT: test the negative case BEFORE the "helmet" case — "without helmet" CONTAINS the
    # substring "helmet", so checking "helmet worn" first would mislabel a bare-headed rider.
    NEG = ("without", "no_helmet", "no-helmet", "no helmet", "nohelmet")
    for b in helmet_model.detect(img):
        cls = b.cls.lower().strip()
        if "turban" in cls:
            out.append(HelmetResult(False, False, "turban — legally exempt, not a violation", b))
        elif any(m in cls for m in NEG) or cls == "no":
            out.append(HelmetResult(True, False, "no helmet detected", b))
        elif "helmet" in cls:
            out.append(HelmetResult(False, False, "helmet worn", b))
    return out
