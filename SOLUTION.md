# Automated Traffic Violation Detection from Photographic Evidence
### Solution Framework & Prototype Proposal — Theme 3 (Problem Statement 3)

> **Bengaluru Traffic AI Hackathon — Round 2 (Prototype Phase)**
> A computer-vision system that ingests traffic images, detects road users, identifies and
> classifies violations, reads number plates, and produces court-admissible annotated evidence —
> with a human-in-the-loop review layer that prevents wrongful challans.

---

## 1. The core insight that shapes everything

The problem asks for **photo** (still-image) violation detection. That single word quietly
determines what is and isn't honestly provable, because some violations are **temporal** or
**contextual** and *cannot* be established from one frame. A serious system must confront this
instead of pretending a single CNN solves all seven violations.

We classify the seven required violations by **what one photo can actually prove**:

| Violation | One photo enough? | What it truly requires |
|---|:---:|---|
| Helmet non-compliance | ✅ Yes | rider + head region |
| Triple riding | ✅ Yes | count persons on a 2-wheeler |
| Stop-line violation | ✅ Conditionally | signal state + stop-line + vehicle position **in frame** |
| Seatbelt non-compliance | ⚠️ Partial | clear windshield view (often blocked by glare/tint) |
| Red-light violation | ⚠️ Hard | signal=red **and motion across line** → motion needs 2 frames |
| Wrong-side driving | ❌ No | lane-direction metadata or a second frame |
| Illegal parking | ❌ No | "stationary over time" + geo no-parking map |

**Design consequence — a two-track engine:**

- **Track A — Frame-decidable violations** (helmet, triple riding, stop-line): decided from the
  image alone with high confidence.
- **Track B — Context-fused violations** (wrong-side, illegal parking, red-light): the image is
  **fused with metadata** — camera geo-location, lane-direction map, traffic-signal-state feed,
  and timestamp pairs — because the pixels alone are insufficient.

This framing is the difference between a demo and a deployable system.

---

## 2. System architecture

```
                         ┌─────────────────────────────────────────────┐
   Traffic image    ───▶ │ [1] INGESTION + METADATA                     │
   (CCTV / e-challan)     │     camera-id, geo, UTC time (NTP), signal   │
                          │     state feed, lane-direction map           │
                          └───────────────────┬─────────────────────────┘
                                              ▼
                          ┌─────────────────────────────────────────────┐
                          │ [2] QUALITY GATE + PREPROCESSING             │
                          │     reject unusable frames • denoise •       │
                          │     deblur • CLAHE (low-light/rain/shadow)   │
                          └───────────────────┬─────────────────────────┘
                                              ▼
                          ┌─────────────────────────────────────────────┐
                          │ [3] DETECTION LAYER (YOLO nano)              │
                          │     vehicles • riders • pillion • pedestrian │
                          │     • signal • stop-line • plate region      │
                          └───────────────────┬─────────────────────────┘
                                              ▼
                          ┌─────────────────────────────────────────────┐
                          │ [4] VIOLATION ENGINE                         │
                          │   Track A (frame): helmet, triple, stop-line │
                          │   Track B (fused): wrong-side, parking, RLV   │
                          │   → confidence score per violation           │
                          └───────────────────┬─────────────────────────┘
                                              ▼
                          ┌─────────────────────────────────────────────┐
                          │ [5] ANPR / OCR                               │
                          │     skew-correct → plate → per-char conf      │
                          └───────────────────┬─────────────────────────┘
                                              ▼
                          ┌─────────────────────────────────────────────┐
                          │ [6] CONFIDENCE ROUTER                        │
                          │     high-conf + safe type → AUTO-ISSUE        │
                          │     else → HUMAN REVIEW QUEUE                 │
                          └───────────────────┬─────────────────────────┘
                                              ▼
                          ┌─────────────────────────────────────────────┐
                          │ [7] EVIDENCE GENERATION                      │
                          │     annotated image • metadata • SHA-256 hash │
                          │     • face-blur bystanders (DPDP Act)         │
                          └───────────────────┬─────────────────────────┘
                                              ▼
                          ┌─────────────────────────────────────────────┐
                          │ [8] ANALYTICS DASHBOARD                      │
                          │     hotspots • trends • searchable records    │
                          │     • per-camera accuracy metrics             │
                          └─────────────────────────────────────────────┘
```

---

## 3. Per-violation edge cases and how we solve each

This is the heart of the solution. For every violation we list the realistic failure mode and the
concrete handling.

### 3.1 Helmet non-compliance  *(Track A — built in prototype)*
| Edge case | Risk | Solution |
|---|---|---|
| Sikh rider in **turban** | Legally **exempt**; flagging = wrongful challan | Dedicated `turban` class; never flag; low-confidence head-covers → review |
| Helmet **held in hand / hung on bike** | False "compliant" or false "present" | Check helmet position **relative to detected head**, not mere presence |
| **Pillion** rider bare-headed | Missed violation | Detect helmet **per person**, not per bike |
| **Cap / hood / scarf** misread as helmet | False compliant | Hard-negative training samples |
| Night / low-res head region | Misclassification | Quality gate + route low-conf to review |

### 3.2 Triple riding  *(Track A — built in prototype)*
| Edge case | Risk | Solution |
|---|---|---|
| **Small child** as 3rd rider | Legal nuance (children often not counted) | Height/size heuristic → borderline to review |
| **Occlusion** (2 look like 3) | False positive | Require person-count confidence + clear separation |
| Person standing **behind** bike, not on it | False positive | Associate persons to the motorcycle by box overlap/proximity |
| Goods/sack mistaken for a person | False positive | Person-class confidence threshold |

### 3.3 Stop-line / Red-light  *(Track B — designed, not in 5-day demo)*
| Edge case | Risk | Solution |
|---|---|---|
| Signal **not in frame** | Can't prove "red" | Camera→signal mapping from metadata, or signal-controller feed keyed by timestamp |
| **Ambulance / fire / VIP / funeral** on red | Wrongful challan | Emergency-vehicle class + whitelist; **always** human-review RLV |
| Stopped past line to **yield to pedestrian** | Wrongful challan | Context tier → human review |
| Crossed on **yellow** | Disputed | Single photo can't prove motion → scope as "stationary past line during red" only |

### 3.4 Seatbelt  *(Track B — designed)*
| Edge case | Risk | Solution |
|---|---|---|
| Tinted windshield / glare / black belt on dark clothes | Belt invisible | If windshield-region confidence low → **"indeterminate," skip** — never guess |
| Rear passengers | Out of camera reach | Front-occupants only; documented limitation |
| Belt worn **behind back** (fake) | Undetectable | Out of scope; flagged honestly in report |

### 3.5 Wrong-side driving  *(Track B — designed)*
| Edge case | Solution |
|---|---|
| No direction in a single photo | Fuse with **per-camera lane-direction map**; vehicle front against legal flow = candidate |
| Legitimate U-turn / diversion | Human review tier |

### 3.6 Illegal parking  *(Track B — designed)*
| Edge case | Solution |
|---|---|
| Can't prove "stationary" from one photo | Require **two photos N minutes apart**, same plate + spot |
| Don't know if it's a no-parking zone | Per-camera **geo no-parking-zone map** |
| Broken-down vehicle / loading-unloading window / disabled permit | Human review tier + permit whitelist |

---

## 4. Cross-cutting (systemic) edge cases — the maturity layer

These apply to **every** violation and are what separate a real system from a classroom model.

1. **Wrongful challan = legal liability.** → **Human-in-the-loop review queue.** Auto-issue only
   above a high confidence threshold and only for *safe* violation types; everything else is
   routed to an officer dashboard. *(Built in prototype.)*
2. **ANPR is the highest-risk component** — one wrong digit fines the wrong citizen. → per-character
   confidence; below threshold = **"unreadable, send to review,"** never auto-issue.
3. **Indian plate reality:** two-line motorcycle plates, Kannada/Hindi scripts, fancy illegal
   fonts, dirty/bent/skewed plates, night glare. → perspective de-skew + "unreadable plate" as a
   first-class outcome.
4. **Evidence admissibility / chain of custody:** NTP-synced UTC timestamps + **SHA-256 hash of the
   original image** stored with metadata so tampering is detectable. *(Built in prototype.)*
5. **Privacy (India DPDP Act, 2023):** **auto-blur faces** of non-violators/bystanders in stored
   evidence. *(Built in prototype.)*
6. **Duplicate detection:** same vehicle across many frames = **one** challan. → dedup by
   plate + time-window + location. *(Built in prototype.)*
7. **Environmental robustness (the brief's preprocessing ask):** low light, rain, fog, shadow,
   motion blur. → CLAHE / denoise / deblur **plus** an honest **quality gate** that rejects
   un-analyzable frames rather than guessing. *(Built in prototype.)*
8. **Domain shift & fairness:** a model tuned on one camera may fail on another or over-flag certain
   areas. → report **per-camera** metrics; keep human review as the safety net.

---

## 4.5 Identity when the plate is NOT captured (and the video path)

A camera often cannot capture a plate — side-angle views, occlusion, glare, dirt, or a missing
front plate. **No algorithm can read a plate that isn't in the pixels.** Pretending otherwise
produces wrong challans. We handle this honestly with a tiered identity strategy:

**Single photo, plate unreadable → vehicle fingerprint (soft identity).** We extract vehicle
**type + dominant colour + viewing angle** (e.g. *"silver/grey car, side view"*), attach it to the
evidence with snapshot + camera + geo + timestamp, and **route to human review** — an officer
matches it against RTO records. It is never auto-issued. *(Built — `src/fingerprint.py`; validated
on a real side-view car where the plate is not visible.)*

**Video + multi-object tracking → identity by TRACK ID, not plate.** This is the robust path
(inspired by ROI-timer parking systems). Using ByteTrack (built into Ultralytics — no DeepSORT
install, CPU-friendly), each vehicle gets a persistent **track ID**. This delivers:

1. **Identity without a plate** — the violation is fully evidenced by track-id + snapshot even if
   the plate is never readable.
2. **Plate voting** — OCR runs across *every* frame of the track; we keep the best read. A plate
   hidden in 90 % of frames is still captured the instant one frame shows it — far better recall
   than a single photo.
3. **Temporal violations unlocked** — **illegal parking** via *ROI + immobility + duration timer*
   (a no-parking polygon; a vehicle whose bbox bottom-edge sits in the ROI and stays immobile past
   a time limit is a violation). The same tracking foundation also enables red-light (motion across
   the line) and wrong-side (direction over frames).

*(Built — `src/tracker.py`; demo clip shows a car enter the zone (moving → no violation) then park
(immobile → timer → `illegal_parking` at 3.0 s), identified as `TRACK#1` because its plate was not
visible — the exact failure case, handled.)*

**Identity decision ladder:** readable plate → auto-issue-eligible · unreadable plate but tracked →
track-id identity + plate-voting + review · single photo, no plate → fingerprint + review.

## 5. Data strategy (no dataset is provided for PS3)

The rule "use only the provided datasets" applies to **PS1 & PS2 only**. PS3 is an idea/prototype
submission with no dataset, so we self-source — using **public, labeled** sources (no scraping):

| Need | Source |
|---|---|
| Vehicles / riders / pedestrians (Indian context) | **IDD — India Driving Dataset (IIIT-Hyderabad)** |
| Helmet / no-helmet / rider | **Roboflow Universe** helmet-detection datasets (YOLO format) |
| Triple riding | Roboflow datasets + derived from rider-count logic |
| Indian number plates | Roboflow / Kaggle Indian license-plate datasets |
| General pretraining | **COCO** (person, motorcycle, car, bus, truck) |
| Rare conditions (night/rain/glare) | Synthetic augmentation of the above |

**Training approach (laptop-constrained):** we **do not train from scratch**. We use **pretrained
YOLO** (COCO gives person/motorcycle/vehicle out of the box → triple-riding works immediately) and
**light fine-tuning** for helmet and plate detection. OCR uses a pretrained recognizer.

---

## 6. Prototype scope (what we build live vs. what we design)

| Built end-to-end in the 5-day prototype | Designed in this framework (finale roadmap) |
|---|---|
| **Helmet** detection (incl. turban-exempt) | Stop-line / red-light (metadata fusion) |
| **Triple riding** (rider-to-bike association) | Seatbelt (windshield analysis) |
| **ANPR / OCR** (de-skew + per-char confidence) | Wrong-side (lane-direction map) |
| Preprocessing + quality gate | Illegal parking (two-frame + geo map) |
| Confidence router + human-review queue | |
| Evidence (annotate + hash + face-blur) + dedup | |
| Streamlit analytics dashboard | |

We chose the three most **reliably single-photo-provable** violations with the **best public Indian
data** — maximizing live-demo success on a laptop while the framework shows we understand all seven.

---

## 7. Tech stack (CPU / laptop friendly)

- **Detection:** YOLO **nano** (Ultralytics) — runs on CPU.
- **Helmet:** two-stage (detect rider → crop head → classify helmet/no-helmet/turban).
- **Triple riding:** person→motorcycle association by box IoU/proximity, count ≥ 3.
- **ANPR:** plate detection → OpenCV perspective de-skew → EasyOCR (CPU) with per-char confidence.
- **App:** **Streamlit** single-command web dashboard.
- **Evidence:** OpenCV annotation, SHA-256 hashing, face-blur; metadata as JSON.

---

## 8. Performance evaluation plan

Per the brief, we evaluate with:

- **Detection / classification:** Precision, Recall, F1, **mAP@0.5** per violation class.
- **ANPR:** character-level accuracy + full-plate exact-match rate.
- **Operational:** false-positive rate (the metric that matters for wrongful challans),
  % auto-issued vs. % routed to review, and **per-image latency** on CPU.
- **Robustness:** accuracy stratified by condition (day/night/rain/blur) — reported honestly,
  including where the model abstains.

---

## 9. Why this solution wins

1. It is **honest about what a photo can and cannot prove**, and engineers around it (two-track).
2. It treats **wrongful challans as the primary risk** and designs a human-in-the-loop guardrail.
3. It handles **India-specific realities** — turbans, regional plates, emergency vehicles, DPDP privacy.
4. It is **buildable on a laptop** and **demoable live**, while the framework covers all seven violations.
5. Evidence is **court-admissible by design** — hashed, timestamped, privacy-preserving.
