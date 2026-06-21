"""Orchestrator: image + metadata -> findings, evidence records, and routing decisions."""
from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import yaml

from src import preprocess, evidence
from src.detect import Detector, load_optional
from src.anpr import read_plate
from src.dedup import Deduper
from src.router import route
from src.violations import triple_riding, helmet, seatbelt, signal_state, red_light

MODEL_VERSION = "proto-0.1"


@dataclass
class Finding:
    vtype: str
    violated: bool
    confidence: float
    needs_review: bool
    note: str
    box: Optional[tuple] = None
    label: str = ""


@dataclass
class PipelineOutput:
    usable: bool
    quality: dict
    plate: dict
    findings: List[Finding] = field(default_factory=list)
    records: List[dict] = field(default_factory=list)
    annotated: Optional[np.ndarray] = None
    boxes: list = field(default_factory=list)  # raw detections, so callers needn't re-run YOLO
    vehicles: list = field(default_factory=list)  # vehicle fingerprints (soft identity, no plate)
    signal: dict = field(default_factory=dict)  # detected traffic-signal state (colour, confidence)


class Pipeline:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as fh:
            self.cfg = yaml.safe_load(fh)
        m = self.cfg["models"]
        self.detector = Detector(m["detector"], self.cfg["routing"]["detect_conf"])
        self.helmet_model = load_optional(m.get("helmet", ""), self.cfg["routing"]["detect_conf"])
        self.plate_model = load_optional(m.get("plate", ""), self.cfg["routing"]["detect_conf"])
        self.seatbelt_model = load_optional(m.get("seatbelt", ""), self.cfg["routing"]["detect_conf"])
        self.deduper = Deduper()

    def process(self, img: np.ndarray, camera: str = "CAM-DEMO", geo: str = "12.97,77.59") -> PipelineOutput:
        cfg = self.cfg
        pc = cfg["preprocess"]
        q = preprocess.assess_quality(img, pc["min_blur_var"], pc["min_brightness"])
        if not q.usable:
            return PipelineOutput(False, q.__dict__, {}, [], [], img, [])

        work = preprocess.enhance(img, q.brightness, pc["min_brightness"], pc["clahe_clip"])
        boxes = self.detector.detect(work)

        findings: List[Finding] = []

        # --- Triple riding (Track A) ---
        tr_cfg = cfg["triple_riding"]
        for r in triple_riding.detect(boxes, tr_cfg["min_riders"], tr_cfg["child_height_ratio"]):
            findings.append(Finding(
                "triple_riding", True, r.motorcycle.conf, r.needs_review,
                r.note or f"{r.rider_count} riders on one motorcycle",
                r.motorcycle.xyxy, f"TRIPLE RIDING ({r.rider_count})"))

        # --- Helmet (Track A; pluggable). Only relevant for two-wheelers — a car/empty scene
        #     can't have a helmet violation, so skip it entirely when no motorcycle is present. ---
        has_motorcycle = any(b.cls == "motorcycle" for b in boxes)
        if has_motorcycle:
            for h in helmet.detect(work, self.helmet_model):
                if h.violated or h.needs_review:
                    findings.append(Finding(
                        "helmet", h.violated, h.head_box.conf if h.head_box else 0.0,
                        h.needs_review, h.note,
                        h.head_box.xyxy if h.head_box else None,
                        "NO HELMET" if h.violated else "HELMET: REVIEW"))

        # --- Seatbelt (Track A; pluggable, fails safe to review). Windshield band of each car. ---
        sb_cfg = cfg.get("seatbelt", {})
        if sb_cfg.get("enable", True):
            for s in seatbelt.detect(work, boxes, self.seatbelt_model,
                                     sb_cfg.get("windshield_top_frac", 0.05),
                                     sb_cfg.get("windshield_bottom_frac", 0.45),
                                     sb_cfg.get("min_brightness", 35.0)):
                if s.violated or s.needs_review:
                    findings.append(Finding(
                        "seatbelt", s.violated, 0.0, s.needs_review, s.note, s.box,
                        "NO SEATBELT" if s.violated else "SEATBELT: REVIEW"))

        # --- Signal-gated context violations: red-light + stop-line. Only when a RED light is
        #     visible AND a stop-line is configured. Otherwise not evaluated (never guessed). ---
        sig_cfg = cfg.get("signal", {})
        rl_cfg = cfg.get("red_light", {})
        signal_info: dict = {}
        if sig_cfg.get("enable", True) and rl_cfg.get("enable", True):
            # dedicated low-confidence pass for traffic lights — they are small/distant and routinely
            # fall below the main detect_conf. IMPORTANT: do NOT pass classes= here. Ultralytics
            # persists predict() kwargs on the shared model, so a classes=[9] call would poison every
            # later detect() to return only traffic lights (empty cars/persons -> "no detection" on
            # the 2nd image onward). Instead predict all classes at low conf and filter in Python.
            from src.detect import Box as _Box
            tl_res = self.detector.model.predict(work, conf=sig_cfg.get("light_conf", 0.20),
                                                 verbose=False)[0]
            tl_boxes = list(boxes)
            for b in (tl_res.boxes or []):
                name = tl_res.names[int(b.cls[0])]
                if name.lower().replace("_", " ") == "traffic light":
                    tl_boxes.append(_Box(name, float(b.conf[0]),
                                         tuple(float(v) for v in b.xyxy[0])))
            sig = signal_state.detect(work, tl_boxes, sig_cfg.get("min_lit", 0.02))
            if sig.light_box is not None:
                signal_info = {"state": sig.state, "confidence": round(sig.confidence, 3),
                               "box": tuple(round(v, 1) for v in sig.light_box)}
            H = work.shape[0]
            for c in red_light.detect(boxes, sig.state, sig.confidence, H,
                                      rl_cfg.get("stop_line_frac", 0.55)):
                findings.append(Finding(
                    c.vtype, c.violated, c.confidence, True, c.note, c.box,
                    "RED-LIGHT JUMP" if c.vtype == "red_light" else "STOP-LINE CROSSED"))

        # --- ANPR: two-stage (detect plate -> rectify -> recognize) when plate.pt is present,
        #     else fall back to whole-frame OCR. Only runs when a vehicle is in view. ---
        from src.anpr import PlateResult
        a = cfg["anpr"]
        has_vehicle = any(b.cls in ("car", "motorcycle", "bus", "truck") for b in boxes)
        plate_box = None
        if self.plate_model is not None:
            pboxes = self.plate_model.detect(work)        # Stage 1: localize the plate
            if pboxes:
                plate_box = max(pboxes, key=lambda b: b.conf).xyxy
        if has_vehicle or plate_box is not None:
            plate = read_plate(work, a["plate_regex"], a["min_char_conf"], plate_box=plate_box)
        else:
            plate = PlateResult("", 0.0, False, "no vehicle detected — ANPR skipped")

        # --- Fingerprint fallback: plate unreadable -> soft identity from vehicle attributes ---
        from src.fingerprint import fingerprint
        vehicles = []
        if not plate.readable and has_vehicle:
            veh_boxes = [b for b in boxes if b.cls in ("car", "motorcycle", "bus", "truck")]
            for b in sorted(veh_boxes, key=lambda z: z.height * (z.xyxy[2] - z.xyxy[0]), reverse=True):
                vehicles.append(fingerprint(work, b.cls, b.xyxy))
        descriptor = vehicles[0].describe() if vehicles else ""

        # --- Evidence: hash original, blur bystanders (keep violator regions) ---
        keep = [f.box for f in findings if f.box]
        annotated = evidence.annotate(work, [f.__dict__ for f in findings])
        if cfg["privacy"]["blur_bystander_faces"]:
            annotated = evidence.blur_bystander_faces(annotated, keep)
        img_hash = evidence.sha256_image(img)

        # --- Route each finding + build records ---
        now = datetime.now(timezone.utc)
        epoch = now.timestamp()
        rcfg = cfg["routing"]
        records = []
        for f in findings:
            # Only suppress duplicates when we can identify the vehicle by a readable plate.
            # Plate-less / review items must never suppress each other across different scenes.
            if plate.readable and self.deduper.is_duplicate(plate.text, f.vtype, camera, epoch):
                continue
            decision = route(f.vtype, f.confidence, f.needs_review, plate.readable,
                             rcfg["safe_for_auto_issue"], rcfg["auto_issue_threshold"])
            records.append({
                "record_id": uuid.uuid4().hex[:12],
                "violation": f.vtype,
                "violated": f.violated,
                "confidence": round(f.confidence, 3),
                "note": f.note,
                "plate": plate.text,
                "plate_confidence": round(plate.confidence, 3),
                "plate_readable": plate.readable,
                "vehicle_fingerprint": descriptor,  # soft identity when plate unreadable
                "action": decision.action,
                "routing_reason": decision.reason,
                "camera_id": camera,
                "geo": geo,
                "timestamp_utc": now.isoformat(),
                "original_sha256": img_hash,
                "model_version": MODEL_VERSION,
            })

        return PipelineOutput(True, q.__dict__, plate.__dict__, findings, records, annotated,
                              boxes, vehicles, signal_info)
