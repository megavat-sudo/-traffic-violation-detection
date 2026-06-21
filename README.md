# Automated Traffic Violation Detection — Prototype

Theme 3 (PS3) — Bengaluru Traffic AI Hackathon, Round 2.
A CPU/laptop-runnable computer-vision pipeline that detects traffic violations from **still images**,
reads number plates, and produces court-admissible annotated evidence — with a human-in-the-loop
guardrail against wrongful challans.

See **[SOLUTION.md](SOLUTION.md)** for the full solution framework, architecture, and the
per-violation edge-case analysis (all seven violations). This README is just how to run it.

## What the prototype does (live)
- **Triple riding** — associates riders to a motorcycle and counts them (fully working on COCO YOLO).
- **ANPR** — Indian-plate OCR with per-detection confidence; unreadable plates → review.
- **Helmet** — two-stage; plug in `models/helmet.pt` (fine-tuned) to activate. Until then it
  routes helmet decisions to review instead of guessing.
- **Quality gate + preprocessing** (CLAHE/denoise), **confidence router** (auto-issue vs review),
  **evidence** (annotated image + SHA-256 hash + bystander face-blur), and **dedup**.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
First run auto-downloads YOLOv8n (~6 MB) and the EasyOCR models (~64 MB).

## Run the demo dashboard (single-photo path)
```bash
source .venv/bin/activate
streamlit run app.py
```
Upload a traffic image → annotated evidence, detected violations, plate text, and the
auto-issue / human-review decision per finding, plus session analytics.

## Run the video + tracking demo (parking, plate-less identity)
```bash
source .venv/bin/activate
python make_demo_video.py        # build a deterministic parking clip + ROI
python - <<'PY'
import numpy as np, json
from src.tracker import VideoTracker
roi = np.load("outputs/demo_roi.npy").tolist()
res = VideoTracker().run("outputs/demo_parking_src.mp4", roi_pts=roi, park_seconds=3.0)
print(json.dumps(res["violations"], indent=2))
PY
```
Produces `outputs/demo_parking_tracked.mp4` with track IDs, the no-parking ROI, the live timer, and
a `PARKING!` flag. Identity falls back to `TRACK#<id>` when the plate is not visible.

## Batch evaluation (does it actually work?)
```bash
python get_data.py --max 10000 --split train     # labeled Open Images set (no credentials)
python batch_eval.py --images-dir data/eval/images --limit 10000
```
Reports detection recall vs ground truth, plate-read rate, routing distribution, latency, and
edge-case buckets. Per-image CSV → `reports/eval_results.csv`.

### When the plate isn't captured
- **Single photo:** `src/fingerprint.py` derives a soft identity (type + colour + view) → review.
- **Video:** `src/tracker.py` identifies by ByteTrack **track ID** + votes the plate across frames.

## Project layout
```
config.yaml            thresholds, model paths, routing policy
app.py                 Streamlit demo dashboard
src/
  preprocess.py        quality gate + enhancement
  detect.py            YOLO wrapper + box helpers (IoU, association)
  violations/
    triple_riding.py   rider-to-bike association + count
    helmet.py          two-stage helmet (turban-exempt), graceful if model absent
  anpr.py              plate de-skew + OCR + Indian-plate regex + confidence
  evidence.py          annotate, SHA-256 hash, bystander face-blur, save record
  router.py            auto-issue vs human-review guardrail
  dedup.py             one vehicle = one challan
  pipeline.py          orchestrator
data/samples/          test images
evidence_store/        generated evidence (image + JSON metadata)
```

## Roadmap to the finale (from SOLUTION.md §6)
- **Day 2:** fine-tune `models/helmet.pt` (helmet / no_helmet / turban) on a Roboflow helmet set.
- **Day 3:** optional `models/plate.pt` plate detector to improve ANPR de-skew.
- **Track B (designed, not in 5-day demo):** stop-line/red-light, seatbelt, wrong-side, illegal
  parking — each requires metadata fusion (signal feed, lane-direction map, geo no-parking map,
  two-frame timing) as detailed in SOLUTION.md.
