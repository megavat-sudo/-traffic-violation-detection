"""Video + multi-object tracking — the robust path the parking article describes.

Identity is the TRACK ID (ByteTrack, built into ultralytics — no DeepSORT install), not the plate.
This buys us three things the single-photo path cannot have:

  1. Identity without a readable plate — a violation is fully evidenced by track-id + snapshot.
  2. Plate VOTING — OCR runs across many frames of the same track; we keep the best read, so a
     plate hidden in 90% of frames is still captured the moment one frame shows it.
  3. Temporal violations — illegal PARKING via ROI + immobility + a duration timer
     (clean, dict-keyed reimplementation of the article's frame_matrix/cache_matrix/viol_matrix).

Timing is frame-based (frame_count / fps) so runs are reproducible regardless of CPU speed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from src.detect import Box, load_optional, iou
from src.violations import triple_riding, helmet, seatbelt, signal_state, red_light
from src.plate_match import PLATE_ALLOW, match_plate as _match_plate

VEHICLE_IDS = [2, 3, 5, 7]    # COCO: car, motorcycle, bus, truck
DETECT_IDS = [0, 2, 3, 5, 7]  # + person, for triple-riding / helmet association


@dataclass
class Track:
    tid: int
    cls: str
    first_frame: int
    last_box: tuple
    best_plate: str = ""
    best_plate_conf: float = 0.0
    immobile_frames: int = 0
    in_zone: bool = False
    start_center: Optional[tuple] = None  # for wrong-side: net displacement over the track's life
    violated: set = field(default_factory=set)


def _bottom_line_hits_roi(box, roi_mask) -> bool:
    """The article's trick: a vehicle is 'in' the zone if its bbox BOTTOM edge (where wheels meet
    the road) overlaps the ROI. Cheaper and more correct than testing the whole box."""
    x1, y1, x2, y2 = (int(v) for v in box)
    yb = min(y2, roi_mask.shape[0] - 1)
    for x in range(max(0, x1 + 5), min(roi_mask.shape[1], x2 - 5), 8):
        if roi_mask[yb, x] == 255:
            return True
    return False


def _movement(cur, prev) -> float:
    """L1 change of the 4 box coords, normalised by box diagonal so the immobility threshold is
    scale-independent (the article used a raw pixel sum, which is camera/zoom dependent)."""
    diag = max(1.0, ((cur[2] - cur[0]) ** 2 + (cur[3] - cur[1]) ** 2) ** 0.5)
    return sum(abs(cur[i] - prev[i]) for i in range(4)) / diag


class VideoTracker:
    def __init__(self, detector_weights: str = "yolov8n.pt",
                 plate_regex: str = r"[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{3,4}",
                 min_plate_conf: float = 0.45,
                 helmet_weights: str = "models/helmet.pt", helmet_conf: float = 0.35,
                 plate_weights: str = "models/plate.pt", min_riders: int = 3,
                 child_height_ratio: float = 0.6,
                 seatbelt_weights: str = "models/seatbelt.pt"):
        from ultralytics import YOLO
        self.model = YOLO(detector_weights)
        self.plate_regex = plate_regex
        self.min_plate_conf = min_plate_conf
        self._reader = None
        self._locator = None  # lazy classical plate locator (fallback when plate.pt finds nothing)
        # Optional fine-tuned helmet model; None -> helmet decisions route to review (graceful).
        self.helmet_model = load_optional(helmet_weights, helmet_conf)
        # Optional dedicated plate detector — lets us localize the plate INSIDE the vehicle crop
        # before OCR. Without it we OCR the whole vehicle box (plate is tiny -> poor reads).
        self.plate_model = load_optional(plate_weights, 0.25)
        self.seatbelt_model = load_optional(seatbelt_weights, helmet_conf)
        self.min_riders = min_riders
        self.child_height_ratio = child_height_ratio

    def _ocr_plate(self, crop: np.ndarray):
        """Read a plate from a vehicle crop. Plate localization is layered: the trained plate.pt
        detector first; if it finds nothing, the model-free classical locator (Sobel + morphology
        + ratio checks); and the whole crop as a final fallback. Each candidate region is upscaled
        and OCR'd, and matching is confusion-tolerant via _match_plate (O/0, I/1 …)."""
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(["en"], gpu=False)
        if crop is None or crop.size == 0:
            return "", 0.0

        regions = []
        # Stage 1a: trained detector localizes the plate inside the vehicle crop.
        if self.plate_model is not None:
            pb = self.plate_model.detect(crop)
            if pb:
                x1, y1, x2, y2 = (int(v) for v in max(pb, key=lambda b: b.conf).xyxy)
                sub = crop[max(0, y1):y2, max(0, x1):x2]
                if sub.size:
                    regions.append(sub)
        # Stage 1b: model-free localization fallback when the detector found nothing.
        if not regions:
            if self._locator is None:
                from src.plate_locate import PlateLocator
                self._locator = PlateLocator()
            for (x1, y1, x2, y2) in self._locator.locate(crop)[:6]:
                regions.append(crop[y1:y2, x1:x2])
            regions.append(crop)         # whole-crop fallback

        best_t, best_c = "", 0.0
        for region in regions:
            if region.shape[0] < 160:    # upscale so glyphs are resolvable
                f = 160.0 / max(1, region.shape[0])
                region = cv2.resize(region, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            for _, text, conf in self._reader.readtext(region, allowlist=PLATE_ALLOW):
                cand = _match_plate(text)
                if cand and conf > best_c:
                    best_t, best_c = cand, float(conf)
        return best_t, best_c

    # net-displacement direction a wrong-side vehicle must oppose (image coords: +x right, +y down)
    _FLOW = {"ltr": (1.0, 0.0), "rtl": (-1.0, 0.0), "ttb": (0.0, 1.0), "btt": (0.0, -1.0)}

    def run(self, video_path: str, roi_pts: Optional[list] = None, park_seconds: float = 3.0,
            immobile_thresh: float = 0.02, ocr_every: int = 8,
            expected_flow: Optional[str] = None, wrong_side_min_disp: float = 0.35,
            detect_seatbelt: bool = True, detect_signal: bool = True,
            stop_line_frac: float = 0.55,
            out_path: str = "outputs/tracked.mp4", max_frames: Optional[int] = None) -> dict:
        import os
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        roi_mask = None
        if roi_pts is not None:
            roi_mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(roi_mask, [np.int32(roi_pts)], 255)

        flow = self._FLOW.get(expected_flow) if expected_flow else None

        tracks: Dict[int, Track] = {}
        violations: List[dict] = []
        frame_num = 0
        seatbelt_warned = [False]   # emit the "model unavailable" review marker only once

        def _emit(kind: str, t: Track, cls: str, box, extra: dict, wants_auto: bool = False):
            """Record a per-track violation once, snapshot the crop as evidence, and ALWAYS
            attach a plate. If frame-voting hasn't landed a confident read yet, OCR the offending
            vehicle right now at the moment of detection."""
            if t.best_plate_conf < self.min_plate_conf:
                x1, y1, x2, y2 = (int(c) for c in box)
                text, conf = self._ocr_plate(frame[y1:y2, x1:x2])
                if conf > t.best_plate_conf:
                    t.best_plate, t.best_plate_conf = text, conf

            readable = t.best_plate_conf >= self.min_plate_conf
            plate = t.best_plate if readable else ""
            # an auto-issued challan needs an identifiable plate; otherwise it must go to a human.
            if not readable:
                action, reason = "review", "plate unreadable — manual identity needed"
            elif wants_auto:
                action, reason = "auto_issue", "plate read + high-confidence detection"
            else:
                action, reason = "review", "detector flagged for human verification"

            v = {"violation": kind, "track_id": t.tid, "class": cls,
                 "plate": plate or "—", "plate_conf": round(t.best_plate_conf, 2),
                 "plate_readable": readable,
                 "identity": plate if readable else f"TRACK#{t.tid} (plate unread)",
                 "frame": frame_num, "action": action, "routing_reason": reason}
            v.update(extra)
            violations.append(v)
            x1, y1, x2, y2 = (int(c) for c in box)
            cv2.imwrite(f"{os.path.dirname(out_path)}/{kind}_track{t.tid}.jpg", frame[y1:y2, x1:x2])

        while True:
            ok, frame = cap.read()
            if not ok or (max_frames is not None and frame_num >= max_frames):
                break
            # Track persons too (DETECT_IDS) so triple-riding / helmet can associate riders to bikes.
            res = self.model.track(frame, persist=True, classes=DETECT_IDS,
                                   tracker="bytetrack.yaml", verbose=False)[0]
            if roi_mask is not None:
                cv2.polylines(frame, [np.int32(roi_pts)], True, (0, 0, 255), 2)

            frame_boxes: List[Box] = []      # all detections this frame, for triple-riding
            box_to_tid: Dict[int, int] = {}  # id(Box) -> track id, for vehicle boxes

            if res.boxes is not None and res.boxes.id is not None:
                for b in res.boxes:
                    tid = int(b.id[0])
                    cid = int(b.cls[0])
                    cls = res.names[cid]
                    box = tuple(float(v) for v in b.xyxy[0])
                    bx = Box(cls, float(b.conf[0]), box)
                    frame_boxes.append(bx)

                    if cid == 0:  # person — used only for rider association, not a tracked vehicle
                        continue
                    box_to_tid[id(bx)] = tid

                    t = tracks.get(tid) or Track(tid, cls, frame_num, box)
                    if t.start_center is None:
                        t.start_center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

                    # ---- plate voting across frames ----
                    if frame_num % ocr_every == 0:
                        x1, y1, x2, y2 = (int(v) for v in box)
                        text, conf = self._ocr_plate(frame[y1:y2, x1:x2])
                        if conf > t.best_plate_conf:
                            t.best_plate, t.best_plate_conf = text, conf

                    # ---- parking: in-zone + immobile + duration timer ----
                    if roi_mask is not None and _bottom_line_hits_roi(box, roi_mask):
                        t.in_zone = True
                        if _movement(box, t.last_box) < immobile_thresh:
                            t.immobile_frames += 1
                        else:
                            t.immobile_frames = 0
                        secs = t.immobile_frames / fps
                        if secs >= park_seconds and "parking" not in t.violated:
                            t.violated.add("parking")
                            _emit("illegal_parking", t, cls, box,
                                  {"duration_s": round(secs, 1)}, wants_auto=True)
                    else:
                        t.in_zone = False
                        t.immobile_frames = 0

                    # ---- wrong-side: net displacement opposes the configured lane flow ----
                    if flow is not None and "wrong_side" not in t.violated:
                        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                        dx = (cx - t.start_center[0]) / w
                        dy = (cy - t.start_center[1]) / h
                        proj = dx * flow[0] + dy * flow[1]  # >0 = with flow, <0 = against
                        if proj <= -wrong_side_min_disp:
                            t.violated.add("wrong_side")
                            _emit("wrong_side_driving", t, cls, box,
                                  {"displacement": round(-proj, 2), "expected_flow": expected_flow})

                    t.last_box = box
                    tracks[tid] = t

                    # ---- annotate ----
                    x1, y1, x2, y2 = (int(v) for v in box)
                    color = (0, 0, 255) if t.violated else (0, 200, 0)
                    secs = t.immobile_frames / fps
                    lbl = f"#{tid} {cls}"
                    if t.best_plate:
                        lbl += f" {t.best_plate}"
                    if t.in_zone:
                        lbl += f" | {secs:.1f}s"
                    if t.violated:
                        lbl += " " + "+".join(sorted(t.violated)).upper()
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, lbl, (x1, max(15, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

                # ---- triple-riding: per-frame association, flagged once per motorcycle track ----
                for tr in triple_riding.detect(frame_boxes, self.min_riders, self.child_height_ratio):
                    tid = box_to_tid.get(id(tr.motorcycle))
                    if tid is None:
                        continue
                    t = tracks[tid]
                    if "triple_riding" in t.violated:
                        continue
                    t.violated.add("triple_riding")
                    _emit("triple_riding", t, "motorcycle", tr.motorcycle.xyxy,
                          {"rider_count": tr.rider_count,
                           "note": tr.note,
                           "needs_review": tr.needs_review},
                          wants_auto=not tr.needs_review)

                # ---- helmet: only when a fine-tuned model is present; associate to bike track ----
                if self.helmet_model is not None:
                    motos = [(box_to_tid[id(bx)], bx) for bx in frame_boxes
                             if bx.cls == "motorcycle" and id(bx) in box_to_tid]
                    for hr in helmet.detect(frame, self.helmet_model):
                        if not hr.violated or hr.head_box is None:
                            continue
                        # Attach the bare head to the bike DIRECTLY BENEATH it. Raw IoU fails here:
                        # a rider's head box sits entirely ABOVE the motorcycle box (zero overlap),
                        # so we match on horizontal containment + the head being above the bike,
                        # then pick the horizontally-closest bike.
                        hx1, hy1, hx2, hy2 = hr.head_box.xyxy
                        hcx = (hx1 + hx2) / 2.0
                        best_tid, best_dx = None, 1e9
                        for mtid, mbx in motos:
                            mx1, my1, mx2, my2 = mbx.xyxy
                            mw = mx2 - mx1
                            if not (mx1 - 0.20 * mw <= hcx <= mx2 + 0.20 * mw):
                                continue
                            if hy1 > my2:           # head must start above the bike's bottom edge
                                continue
                            dx = abs(hcx - (mx1 + mx2) / 2.0)
                            if dx < best_dx:
                                best_tid, best_dx = mtid, dx
                        if best_tid is None:
                            continue
                        t = tracks[best_tid]
                        if "no_helmet" in t.violated:
                            continue
                        t.violated.add("no_helmet")
                        _emit("no_helmet", t, "motorcycle", t.last_box,
                              {"note": hr.note}, wants_auto=True)

                # ---- seatbelt: model-gated; absent model -> one review marker per video ----
                if detect_seatbelt:
                    if self.seatbelt_model is None:
                        if not seatbelt_warned[0] and any(
                                bx.cls in ("car", "truck", "bus") for bx in frame_boxes):
                            seatbelt_warned[0] = True
                            violations.append({
                                "violation": "seatbelt", "track_id": None, "class": "car",
                                "plate": "—", "plate_readable": False, "identity": "—",
                                "frame": frame_num, "action": "review",
                                "routing_reason": "seatbelt model unavailable — routed to review"})
                    else:
                        for bx in frame_boxes:
                            if bx.cls not in ("car", "truck", "bus"):
                                continue
                            tid = box_to_tid.get(id(bx))
                            if tid is None or "no_seatbelt" in tracks[tid].violated:
                                continue
                            for s in seatbelt.detect(frame, [bx], self.seatbelt_model):
                                if s.violated:
                                    tracks[tid].violated.add("no_seatbelt")
                                    _emit("no_seatbelt", tracks[tid], bx.cls, bx.xyxy,
                                          {"note": s.note})
                                    break

                # ---- red-light / stop-line: read the signal, then vehicle geometry on RED ----
                if detect_signal and frame_num % 5 == 0:
                    # no classes= here — it would persist on the shared model and break .track()
                    tlres = self.model.predict(frame, conf=0.25, verbose=False)[0]
                    tlb = []
                    if tlres.boxes is not None:
                        for b in tlres.boxes:
                            name = tlres.names[int(b.cls[0])]
                            if name.lower().replace("_", " ") == "traffic light":
                                tlb.append(Box(name, float(b.conf[0]),
                                               tuple(float(v) for v in b.xyxy[0])))
                    sig = signal_state.detect(frame, tlb)
                    if sig.light_box is not None:
                        # show the detected signal colour on the frame (green/yellow too, not only red)
                        sc = {"red": (0, 0, 255), "yellow": (0, 200, 255),
                              "green": (0, 200, 0)}.get(sig.state, (180, 180, 180))
                        lx1, ly1, lx2, ly2 = (int(v) for v in sig.light_box)
                        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), sc, 2)
                        cv2.putText(frame, f"SIGNAL: {sig.state.upper()}", (10, 28),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, sc, 2, cv2.LINE_AA)
                    if sig.state == "red":
                        ly = int(stop_line_frac * h)
                        cv2.line(frame, (0, ly), (w, ly), (0, 128, 255), 2)
                        veh = [bx for bx in frame_boxes
                               if bx.cls in ("car", "motorcycle", "bus", "truck")]
                        for c in red_light.detect(veh, sig.state, sig.confidence, h, stop_line_frac):
                            tid = next((box_to_tid[id(bx)] for bx in veh
                                        if bx.xyxy == c.box and id(bx) in box_to_tid), None)
                            if tid is None or c.vtype in tracks[tid].violated:
                                continue
                            tracks[tid].violated.add(c.vtype)
                            _emit(c.vtype, tracks[tid], tracks[tid].cls, c.box, {"note": c.note})

            writer.write(frame)
            frame_num += 1

        cap.release()
        writer.release()
        return {"frames": frame_num, "tracks": len(tracks), "violations": violations,
                "output_video": out_path}
