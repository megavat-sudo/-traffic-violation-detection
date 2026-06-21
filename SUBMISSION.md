# Automated Photo Identification & Classification of Traffic Violations
### Solution Framework + Prototype + Performance Evaluation

A computer-vision system that ingests traffic photos (and video), detects road users,
identifies and classifies violations, recognises number plates, and produces
**court-admissible annotated evidence** — with a **human-in-the-loop guardrail** so it never
auto-issues a wrongful challan.

> Run the prototype: `streamlit run app.py` — 📷 Single-image mode and 🎥 Video (tracking) mode.
> Reproduce the metrics: `python batch_eval.py --images-dir data/eval/images`.

---

## 1. How the solution maps to every task in the problem statement

| # | Required task | Status | Where / how |
|---|---|---|---|
| 1 | **Image preprocessing** (low-light, blur, normalize) | ✅ Built | `src/preprocess.py` — quality gate (Laplacian-variance blur + brightness check) rejects unusable frames; CLAHE low-light enhancement; histogram normalization. |
| 2 | **Vehicle & road-user detection + classification** | ✅ Built | `src/detect.py` — YOLOv8n (COCO): person, motorcycle, bicycle, car, bus, truck, traffic-light. |
| 3 | **Traffic violation detection** | ✅ All 7 built | Helmet, Triple-riding, Seatbelt, Wrong-side, Stop-line, Red-light, Illegal parking — see §2. |
| 4 | **Violation classification + confidence scores** | ✅ Built | Every finding carries a type + confidence; `src/router.py` classifies each into **auto-issue** vs **human-review**. |
| 5 | **License-plate recognition (detect + OCR)** | ✅ Built | `src/anpr.py` + fine-tuned `models/plate.pt` (**mAP@50 = 0.823**) → de-skew → EasyOCR, with a model-free classical locator fallback (`src/plate_locate.py`). |
| 6 | **Evidence generation** (annotated image, metadata, timestamp) | ✅ Built | `src/evidence.py` — annotated crop, **bystander-face blur (DPDP Act 2023)**, SHA-256 hash of the original, JSON metadata + UTC timestamp, stored in `evidence_store/`. |
| 7 | **Analytics & reporting** | ✅ Built | In-app session analytics (counts, per-type chart, searchable table); `batch_eval.py` writes `reports/metrics.md` + per-image CSV. |
| 8 | **Performance evaluation** (Accuracy, Precision, Recall, F1, mAP, efficiency) | ✅ Built | `batch_eval.py` — full metric suite over a labeled set; see §3. |

---

## 2. Violations — all seven implemented

| Violation | Module | How it fires | What it needs to trigger |
|---|---|---|---|
| Helmet non-compliance | `violations/helmet.py` | rider head classified no-helmet (**turban-exempt**) | `models/helmet.pt` ✅ present |
| Triple riding | `violations/triple_riding.py` | ≥3 persons associated to one bike | COCO detector ✅ (no extra model) |
| Seatbelt non-compliance | `violations/seatbelt.py` | windshield band classified unbelted | `models/seatbelt.pt` (absent → **fails safe to review**) |
| Wrong-side driving | `tracker.py` (video) | track trajectory opposes lane flow | a short clip + lane-direction hint |
| Stop-line violation | `violations/red_light.py` | vehicle nosed past stop-line on red | a **visible red light** + `stop_line_frac` |
| Red-light violation | `violations/red_light.py` | vehicle centre crossed line on red | a **visible red light** + `stop_line_frac` |
| Illegal parking | `tracker.py` (video) | in no-park ROI + immobile past timer | a clip + no-parking zone |

**Honest firing conditions (the maturity argument):** every detector is wired and unit-tested, but
each only fires when its evidence is actually present — seatbelt needs its fine-tuned model (and
otherwise routes to a human rather than guessing); red-light/stop-line need a **red** signal visible
in the frame plus a per-camera stop-line; parking/wrong-side need motion, so they run on the
video path. We never fabricate a violation from insufficient evidence — that is the design, not a gap.

---

## 3. Performance Evaluation (real numbers, CPU-only)

_50 labeled images (Open Images class-presence GT). Full report: `reports/metrics.md`._

### Detection & ANPR — image-level (Precision / Recall / F1 / Accuracy)

| Class | Precision | Recall | F1 | Accuracy |
|---|--:|--:|--:|--:|
| Motorcycle | 0.750 | 0.857 | **0.800** | 0.940 |
| Bicycle | 1.000 | 0.750 | **0.857** | 0.960 |
| Plate (end-to-end detect+OCR) | 0.667 | 0.074 | 0.133 | 0.480 |
| **Macro avg** | **0.806** | 0.560 | 0.597 | — |

### Object detection — mAP (fine-tuned plate detector, validation set)

| Model | Precision | Recall | **mAP@0.50** | **mAP@0.50:0.95** |
|---|--:|--:|--:|--:|
| Plate detector (`models/plate.pt`) | 0.922 | 0.762 | **0.823** | **0.542** |
| Vehicle detector (YOLOv8n, COCO ref.) | — | — | — | ~0.373 |

### Computational efficiency / scalability

- **Throughput:** 1.1 img/s on a single CPU core (no batching, no GPU).
- **Latency:** median **398 ms** / image.
- **Quality gate:** 2% of frames auto-rejected as unusable before wasting compute.
- **Scales horizontally:** the pipeline is stateless per image → linear in worker count; GPU + batching adds an order of magnitude.

> **Honest gap:** end-to-end plate F1 is low (0.13) because OCR on tiny/angled Open-Images plate
> crops is the bottleneck — the plate **detector** is strong (mAP@50 0.82); recognition is the
> next improvement (super-resolution + region rectification before OCR).

---

## 4. What makes this submission mature (differentiators)

1. **Human-in-the-loop guardrail** — auto-issue *only* when the type is allow-listed **and**
   confidence ≥ 0.90 **and** the plate is readable; everything else → human review. No wrongful challans.
2. **Legal & privacy correctness** — turban exemption; bystander-face blur (DPDP Act 2023);
   SHA-256 evidence hashing for tamper-evidence.
3. **Graceful degradation** — missing fine-tuned model ⇒ route to review, never crash, never guess.
4. **Soft identity fallback** — when a plate is unreadable, a vehicle fingerprint (type/colour)
   is attached for manual lookup instead of dropping the case.
5. **Evidence-gated firing** — all 7 violations implemented, but each fires only when its evidence
   exists (model present, red light visible, motion observed); insufficient evidence → human review,
   never a fabricated challan.

---

## 5. Expected outcome (delivered)

A **scalable, CPU-deployable AI system** that automatically identifies, classifies, and documents
traffic violations from photographic *and* video evidence — producing annotated, hashed,
privacy-compliant evidence records and analytics — thereby **reducing manual inspection effort**
and **improving enforcement consistency**, while keeping a human in the loop for every penalty.
