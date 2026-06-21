# Submission Form — copy-paste fields

## Title
Automated Photo Identification & Classification of Traffic Violations using Computer Vision

## Theme
Theme 3 / PS3 — Automated Photo Identification and Classification of Traffic Violations

---

## Description

**A computer-vision system that turns raw traffic camera images and video into court-ready,
privacy-compliant violation evidence — with a human-in-the-loop guardrail so it never auto-issues
a wrongful challan.**

**Problem.** Traffic cameras generate huge volumes of images daily. Manual inspection is slow,
inconsistent, and error-prone. Our system automatically preprocesses each image, detects road
users, identifies and classifies violations, reads the number plate, and generates annotated
evidence with metadata — keeping a human reviewer in the loop for every penalty.

**All 7 required violations are implemented:**
1. Helmet non-compliance (turban-exempt — Sikh riders are never flagged)
2. Seatbelt non-compliance (windshield analysis on 4-wheelers only)
3. Triple riding (rider-to-motorcycle association)
4. Wrong-side driving (vehicle trajectory vs. lane direction — video)
5. Stop-line violation (vehicle position vs. stop-line on a red signal)
6. Red-light violation (vehicle crossing the line on a red signal)
7. Illegal parking (no-parking zone + immobility + duration timer — video)

**Full pipeline (maps to every task in the problem statement):**
- **Preprocessing** — quality gate (blur/brightness) + CLAHE low-light enhancement; rejects unusable frames.
- **Detection & classification** — YOLOv8n (COCO) for vehicles, riders, pedestrians; per-violation confidence scores.
- **License-plate recognition** — fine-tuned plate detector + EasyOCR, with a model-free classical
  fallback locator; de-skew + per-character confidence.
- **Evidence generation** — annotated image, bystander-face blur (DPDP Act 2023), SHA-256 hash of the
  original (tamper-evidence), JSON metadata + UTC timestamp, stored per record.
- **Routing guardrail** — a violation is auto-issued ONLY if it is an allow-listed type AND confidence ≥ 0.90
  AND the plate is readable; everything else → human review. No wrongful challans.
- **Analytics & reporting** — in-app session dashboard (counts, per-type breakdown, searchable table)
  plus a batch evaluation report.

**Performance (CPU-only, reproducible via `batch_eval.py`):**
- Fine-tuned plate detector: **mAP@0.50 = 0.823**, mAP@0.50:0.95 = 0.542, Precision 0.922, Recall 0.762.
- Detection F1: Motorcycle 0.80, Bicycle 0.857 (macro Precision 0.806).
- Throughput ~1.1 img/s, median latency ~0.4 s on a single CPU core (scales linearly with workers; GPU adds an order of magnitude).

**What makes it mature:** evidence-gated firing (each detector fires only when its evidence exists,
else routes to a human, never guesses), legal/privacy correctness (turban exemption, face blur,
hashing), graceful degradation (a missing model routes to review instead of crashing), and modality
honesty (temporal violations are proven on a video-tracking path, not faked from a single still).

**Tech stack:** Python · YOLOv8n · EasyOCR · ByteTrack · OpenCV · Streamlit. Runs on a laptop CPU.

---

## Instructions to Run

```bash
# 1. From the project root, create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the interactive dashboard
streamlit run app.py
#    -> opens http://localhost:8501

# 4a. IMAGE mode: choose "Single image", upload a traffic photo (or use data/eval/images/*.jpg).
#     Detects helmet, seatbelt, triple-riding, stop-line, red-light, plate + signal state.

# 4b. VIDEO mode: choose "Video (tracking)" and use a bundled sample:
#       data/videos/car-detection.mp4         (real traffic)
#       outputs/demo_helmet_src.mp4           (triggers helmet + triple-riding)
#       outputs/demo_parking_src.mp4          (triggers illegal parking)
#     Set the lane direction (wrong-side) and stop-line position, then "Run tracking".

# 5. Reproduce the evaluation metrics (Accuracy / Precision / Recall / F1 / mAP)
python batch_eval.py --images-dir data/eval/images
#    -> writes reports/metrics.md and reports/eval_results.csv
```

Notes for reviewers:
- First run downloads the YOLOv8n weights and loads EasyOCR (one-time, ~30 s).
- Everything runs CPU-only; no GPU required.
- Seatbelt has its full code path but needs a fine-tuned `models/seatbelt.pt` to classify; without it,
  it safely routes cars to review. Red-light/stop-line require a visible red signal in the frame.

---

## Demo Link
- Running app (local): http://localhost:8501  (start with `streamlit run app.py`)
- One-page results summary (hosted): <PASTE the artifact link you were given>

## Repository URL
<PASTE your GitHub/Bitbucket URL — or use the uploaded source-code zip>

## Custom Attachment (suggested)
- `SUBMISSION.md` — full solution framework mapping all 8 tasks to the implementation + metrics.
- `reports/metrics.md` — the raw performance-evaluation report (P / R / F1 / Accuracy / mAP).
