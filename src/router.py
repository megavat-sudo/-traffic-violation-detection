"""Confidence router — the guardrail against wrongful challans.

A violation is AUTO-ISSUED only if ALL hold:
  1. its type is in the `safe_for_auto_issue` allowlist,
  2. its confidence >= auto_issue_threshold,
  3. it does not need review (e.g. possible child, unreadable plate),
  4. a readable plate exists (you cannot issue a challan to an unknown vehicle).
Everything else is routed to the HUMAN REVIEW QUEUE.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Decision:
    action: str   # "auto_issue" | "review"
    reason: str


def route(vtype: str, confidence: float, needs_review: bool, plate_readable: bool,
          safe_types: list, threshold: float) -> Decision:
    if needs_review:
        return Decision("review", "flagged for manual verification")
    if vtype not in safe_types:
        return Decision("review", f"'{vtype}' not eligible for auto-issue")
    if confidence < threshold:
        return Decision("review", f"confidence {confidence:.2f} < {threshold}")
    if not plate_readable:
        return Decision("review", "plate unreadable — cannot issue to unknown vehicle")
    return Decision("auto_issue", f"high-confidence {vtype} with readable plate")
