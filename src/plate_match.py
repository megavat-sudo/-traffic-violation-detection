"""Shared Indian-plate matching — used by both the image pipeline (anpr.py) and the video
tracker (tracker.py) so plate parsing behaves identically on both paths.

Indian plate format: LL · D(D) · L(LL) · DDDD  (state · RTO · series · number).
OCR commonly slips between visually similar glyphs (O/0, I/1, S/5, Z/2, B/8 …). We coerce each
plate segment toward the character class it must be, then keep the minimal-edit valid plate — so a
near-miss read still resolves, without inventing a plate out of garbage text.
"""
from __future__ import annotations
import re

# OCR restricted to plate glyphs (kills punctuation / stray symbols up front).
PLATE_ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# Common OCR confusions, split by which way to coerce a char inside a known plate segment.
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "J": "1",
             "Z": "2", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}
_TO_ALPHA = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
_PLATE_CANON = re.compile(r"[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{3,4}")


def _coerce_window(w: str):
    """Coerce a fixed-length token into a valid Indian plate by nudging each segment with the
    confusion maps; return (plate, edit_cost). Keeps the candidate needing the FEWEST changes."""
    L = len(w)
    best, best_cost = "", 99
    for tail in (4, 3):          # number block (modern 4, older 3)
        for rto in (2, 1):       # RTO digits — 2 is the common modern case, tried first
            ser = L - 2 - rto - tail
            if not (0 <= ser <= 3):
                continue
            st = "".join(_TO_ALPHA.get(c, c) for c in w[:2])
            rt = "".join(_TO_DIGIT.get(c, c) for c in w[2:2 + rto])
            se = "".join(_TO_ALPHA.get(c, c) for c in w[2 + rto:2 + rto + ser])
            nm = "".join(_TO_DIGIT.get(c, c) for c in w[2 + rto + ser:])
            cand = st + rt + se + nm
            if _PLATE_CANON.fullmatch(cand):
                cost = sum(a != b for a, b in zip(w, cand))
                if cost < best_cost:
                    best, best_cost = cand, cost
    return best, best_cost


def match_plate(raw: str) -> str:
    """Pull an Indian plate out of an OCR token. Slides over the plausible plate lengths (8-10),
    coerces each window, and keeps the longest minimal-edit valid plate — robust to OCR slips and
    to plate text embedded in noisier surrounding reads. Returns "" if nothing plate-like."""
    s = re.sub(r"[^A-Z0-9]", "", raw.upper())
    if len(s) < 8:
        return ""
    fallback, fb_cost = "", 99
    # Prefer the LONGEST plausible plate (don't let a zero-edit substring drop a real leading
    # char); within a length, fewest edits. Accept a length as soon as it matches cleanly (<=2
    # edits); otherwise keep the global cheapest as a fallback.
    for L in (10, 9, 8):
        if len(s) < L:
            continue
        best, best_cost = "", 99
        for start in range(0, len(s) - L + 1):
            cand, cost = _coerce_window(s[start:start + L])
            if cand and cost < best_cost:
                best, best_cost = cand, cost
        if best and best_cost <= 2:
            return best
        if best and best_cost < fb_cost:
            fallback, fb_cost = best, best_cost
    return fallback
