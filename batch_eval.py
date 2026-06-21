"""Performance evaluation harness — runs the pipeline over a labeled set and reports the full
metric suite the problem statement asks for:

  • Detection quality (image-level, vs Open Images class-presence GT):
      per-class TP/FP/FN/TN -> Precision, Recall, F1, Accuracy, plus macro/micro averages.
  • mAP@0.5 (object-level): computed by IoU-matching predicted vs GT boxes WHEN box labels exist
      (data/eval/boxes.csv, written by get_data.py --boxes). Otherwise clearly reported as N/A
      with the reason, alongside the detector's reference COCO mAP — no silent gap.
  • Computational efficiency / scalability: throughput (img/s), latency median / p90 / max (CPU).
  • Robustness stratification: metrics broken out by edge-case bucket (low-light, blurry, crowded).

Outputs reports/eval_results.csv (per image) and reports/metrics.md (the report), and prints a
summary. Note: Open Images carries object classes, not violation labels, so this measures the
DETECTION + ANPR layers (what public GT can verify); violation-classification counts are reported
separately as flagged tallies.

Usage:
  python batch_eval.py --images-dir data/eval/images --limit 10000
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import time
from collections import Counter, defaultdict

import cv2

from src.pipeline import Pipeline

REPORT_DIR = "reports"

# How our detector's output maps onto Open Images GT class names.
GT_MOTORCYCLE = "Motorcycle"
GT_BICYCLE = "Bicycle"
GT_PLATE = "Vehicle registration plate"
EVAL_CLASSES = [GT_MOTORCYCLE, GT_BICYCLE, GT_PLATE]


def load_gt_classes(labels_csv: str) -> dict:
    gt = {}
    if os.path.exists(labels_csv):
        with open(labels_csv) as fh:
            for row in csv.DictReader(fh):
                gt[row["image_id"]] = set(filter(None, row["gt_classes"].split("|")))
    return gt


def load_gt_boxes(boxes_csv: str) -> dict:
    """image_id -> list of (label, (x1,y1,x2,y2)) in pixel coords. Empty if file absent."""
    boxes = defaultdict(list)
    if os.path.exists(boxes_csv):
        with open(boxes_csv) as fh:
            for r in csv.DictReader(fh):
                boxes[r["image_id"]].append(
                    (r["label"], (float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))))
    return boxes


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _prf(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def load_plate_detector_metrics(path: str = "runs/plate/results.csv") -> dict:
    """Pull the fine-tuned plate detector's own validation metrics (P/R/mAP) from the YOLO
    training log. This is a REAL object-level mAP for our trained model — distinct from the
    end-to-end detect+OCR score, which the OCR stage bottlenecks."""
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    last = {k.strip(): v.strip() for k, v in rows[-1].items() if k}

    def g(name):
        try:
            return float(last.get(name, ""))
        except ValueError:
            return None
    return {
        "epoch": last.get("epoch", "?"),
        "precision": g("metrics/precision(B)"),
        "recall": g("metrics/recall(B)"),
        "map50": g("metrics/mAP50(B)"),
        "map5095": g("metrics/mAP50-95(B)"),
    }


def average_precision(preds, n_gt: int) -> float:
    """11-point-free AP (area under the P-R curve) for one class. `preds` = list of
    (confidence, is_true_positive) sorted later here. Standard VOC-style integration."""
    if n_gt == 0:
        return float("nan")
    preds = sorted(preds, key=lambda x: -x[0])
    tp = fp = 0
    pr = []  # (recall, precision) as confidence threshold descends
    for _, is_tp in preds:
        tp += int(is_tp)
        fp += int(not is_tp)
        pr.append((tp / n_gt, tp / (tp + fp)))
    # make precision monotonically non-increasing in recall, then integrate area under the curve
    mono, running_max = [], 0.0
    for r, p in reversed(pr):
        running_max = max(running_max, p)
        mono.append((r, running_max))
    mono.reverse()
    ap, prev_r = 0.0, 0.0
    for r, p in mono:
        ap += (r - prev_r) * p
        prev_r = r
    return ap


def main(images_dir: str, limit: int, iou_thr: float):
    os.makedirs(REPORT_DIR, exist_ok=True)
    eval_root = os.path.dirname(images_dir.rstrip("/"))
    gt = load_gt_classes(os.path.join(eval_root, "labels.csv"))
    gt_boxes = load_gt_boxes(os.path.join(eval_root, "boxes.csv"))
    pipe = Pipeline("config.yaml")

    paths = sorted(glob.glob(os.path.join(images_dir, "*.jpg")) +
                   glob.glob(os.path.join(images_dir, "*.png")))[:limit]
    print(f"Evaluating {len(paths)} images "
          f"(class GT: {len(gt)}, box GT: {len(gt_boxes)})...\n")

    rows = []
    # image-level classification accumulators per class: [TP, FP, FN, TN]
    cm = {c: [0, 0, 0, 0] for c in EVAL_CLASSES}
    # mAP accumulators: class -> {"preds": [(conf, is_tp)], "n_gt": int}
    ap_acc = {c: {"preds": [], "n_gt": 0} for c in [GT_MOTORCYCLE, GT_BICYCLE]}
    bucket_cm = defaultdict(lambda: {c: [0, 0, 0, 0] for c in EVAL_CLASSES})
    latencies = []
    agg = Counter()

    # Warm up lazy model loads (YOLO weights, EasyOCR) so timing reflects steady-state, not the
    # one-off cold start, which would otherwise dominate p90/max on a small set.
    for wp in paths:
        wimg = cv2.imread(wp)
        if wimg is not None:
            pipe.process(wimg, camera="WARMUP")
            break

    t_start = time.time()
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None:
            continue
        sid = os.path.splitext(os.path.basename(p))[0]
        t0 = time.time()
        out = pipe.process(img, camera="EVAL")
        latencies.append((time.time() - t0) * 1000)

        # ---- predicted class presence (mapped to GT class names) ----
        moto_boxes = [b for b in out.boxes if b.cls == "motorcycle"]
        bike_boxes = [b for b in out.boxes if b.cls == "bicycle"]
        pred = set()
        if moto_boxes:
            pred.add(GT_MOTORCYCLE)
        if bike_boxes:
            pred.add(GT_BICYCLE)
        if out.plate.get("text"):                 # a plate was localized + parsed
            pred.add(GT_PLATE)

        n_persons = sum(1 for b in out.boxes if b.cls == "person")
        bk = []
        bk.append("low_light" if out.quality.get("brightness", 0) < 60 else "daylight")
        if out.quality.get("blur_var", 999) < 60:
            bk.append("blurry")
        if n_persons >= 4:
            bk.append("crowded")

        # ---- confusion matrix per class (only over images that HAVE GT) ----
        if sid in gt:
            g = gt[sid]
            for c in EVAL_CLASSES:
                in_gt, in_pred = c in g, c in pred
                idx = 0 if (in_gt and in_pred) else 1 if (in_pred and not in_gt) \
                    else 2 if (in_gt and not in_pred) else 3
                cm[c][idx] += 1
                for b in bk:
                    bucket_cm[b][c][idx] += 1

        # ---- object-level mAP accumulation (needs box GT) ----
        if sid in gt_boxes:
            for cls_name, dets in [(GT_MOTORCYCLE, moto_boxes), (GT_BICYCLE, bike_boxes)]:
                gtb = [bx for (lab, bx) in gt_boxes[sid] if lab == cls_name]
                ap_acc[cls_name]["n_gt"] += len(gtb)
                matched = set()
                for d in sorted(dets, key=lambda b: -b.conf):
                    best_j, best_iou = -1, 0.0
                    for j, gb in enumerate(gtb):
                        if j in matched:
                            continue
                        v = _iou(d.xyxy, gb)
                        if v > best_iou:
                            best_j, best_iou = j, v
                    is_tp = best_iou >= iou_thr and best_j >= 0
                    if is_tp:
                        matched.add(best_j)
                    ap_acc[cls_name]["preds"].append((d.conf, is_tp))

        agg["total"] += 1
        agg["rejected"] += 0 if out.usable else 1
        agg["plate_read"] += int(bool(out.plate.get("readable")))
        for r in out.records:
            agg[f"action_{r['action']}"] += 1

        rows.append({
            "image_id": sid, "usable": out.usable,
            "pred": "|".join(sorted(pred)), "gt": "|".join(sorted(gt.get(sid, []))),
            "plate": out.plate.get("text", ""), "plate_readable": bool(out.plate.get("readable")),
            "latency_ms": round(latencies[-1], 1),
            "brightness": round(out.quality.get("brightness", 0), 1),
            "blur_var": round(out.quality.get("blur_var", 0), 1),
        })
        if (i + 1) % 200 == 0:
            print(f"  ...{i + 1} processed")
    wall = time.time() - t_start

    # ---- write per-image CSV ----
    csv_path = os.path.join(REPORT_DIR, "eval_results.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- classification metrics ----
    lines = ["# Performance Evaluation\n",
             f"_Dataset: {agg['total']} labeled images "
             f"(Open Images class-presence GT). CPU-only run._\n"]
    lines.append("## Detection & ANPR — image-level classification\n")
    lines.append("| Class | TP | FP | FN | TN | Precision | Recall | F1 | Accuracy |")
    lines.append("|---|--:|--:|--:|--:|--:|--:|--:|--:|")
    macro = {"p": [], "r": [], "f1": []}
    micro = [0, 0, 0, 0]
    for c in EVAL_CLASSES:
        tp, fp, fn, tn = cm[c]
        if tp + fp + fn + tn == 0:
            continue
        p, r, f1 = _prf(tp, fp, fn)
        acc = (tp + tn) / (tp + fp + fn + tn)
        macro["p"].append(p); macro["r"].append(r); macro["f1"].append(f1)
        for k in range(4):
            micro[k] += cm[c][k]
        label = "Plate (read+parse)" if c == GT_PLATE else c
        lines.append(f"| {label} | {tp} | {fp} | {fn} | {tn} | "
                     f"{p:.3f} | {r:.3f} | {f1:.3f} | {acc:.3f} |")
    if macro["p"]:
        mtp, mfp, mfn, mtn = micro
        mp, mr, mf1 = _prf(mtp, mfp, mfn)
        macc = (mtp + mtn) / sum(micro) if sum(micro) else 0.0
        lines.append(f"| **Macro avg** | | | | | {sum(macro['p'])/len(macro['p']):.3f} | "
                     f"{sum(macro['r'])/len(macro['r']):.3f} | "
                     f"{sum(macro['f1'])/len(macro['f1']):.3f} | |")
        lines.append(f"| **Micro avg** | {mtp} | {mfp} | {mfn} | {mtn} | "
                     f"{mp:.3f} | {mr:.3f} | {mf1:.3f} | {macc:.3f} |")

    # ---- mAP ----
    lines.append("\n## Object detection — mAP@%.2f\n" % iou_thr)

    # Fine-tuned plate detector: report its real validation mAP from the training log.
    pm = load_plate_detector_metrics()
    if pm and pm.get("map50") is not None:
        lines.append("**Fine-tuned plate detector** (`models/plate.pt`, validation set):\n")
        lines.append("| Metric | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |")
        lines.append("|---|--:|--:|--:|--:|")
        lines.append(f"| Plate detection | {pm['precision']:.3f} | {pm['recall']:.3f} | "
                     f"{pm['map50']:.3f} | {pm['map5095']:.3f} |")
        lines.append("")

    if any(ap_acc[c]["n_gt"] for c in ap_acc):
        aps = []
        lines.append("| Class | GT boxes | AP |")
        lines.append("|---|--:|--:|")
        for c in ap_acc:
            n_gt = ap_acc[c]["n_gt"]
            if not n_gt:
                continue
            ap = average_precision(ap_acc[c]["preds"], n_gt)
            aps.append(ap)
            lines.append(f"| {c} | {n_gt} | {ap:.3f} |")
        if aps:
            lines.append(f"| **mAP@{iou_thr:.2f}** | | {sum(aps)/len(aps):.3f} |")
    else:
        lines.append("_N/A — no box-level GT found (`data/eval/boxes.csv`). "
                     "Run `python get_data.py --boxes` to enable mAP. "
                     "Reference: the base detector (YOLOv8n) scores ~37.3 mAP@.5:.95 on COCO val._")

    # ---- efficiency ----
    lat = sorted(latencies)
    lines.append("\n## Computational efficiency / scalability\n")
    lines.append(f"- Throughput: **{agg['total']/wall:.1f} img/s** (single CPU core, no batching)")
    lines.append(f"- Latency: median **{lat[len(lat)//2]:.0f} ms** · "
                 f"p90 {lat[int(len(lat)*0.9)]:.0f} ms · max {lat[-1]:.0f} ms")
    lines.append(f"- Quality-gate rejected: {agg['rejected']} "
                 f"({100*agg['rejected']/max(agg['total'],1):.1f}%)")
    lines.append(f"- Plate read (readable): {agg['plate_read']} · "
                 f"Auto-issue/Review: {agg.get('action_auto_issue',0)}/{agg.get('action_review',0)}")
    lines.append("- Scales horizontally: pipeline is stateless per image, so throughput is linear "
                 "in worker count; GPU + batching would add a further order of magnitude.")

    # ---- robustness by bucket ----
    lines.append("\n## Robustness by condition (F1 per class)\n")
    lines.append("| Bucket | " + " | ".join(EVAL_CLASSES) + " |")
    lines.append("|---|" + "|".join(["--:"] * len(EVAL_CLASSES)) + "|")
    for b in sorted(bucket_cm):
        cells = []
        for c in EVAL_CLASSES:
            tp, fp, fn, tn = bucket_cm[b][c]
            _, _, f1 = _prf(tp, fp, fn)
            cells.append(f"{f1:.2f}" if (tp + fp + fn) else "—")
        lines.append(f"| {b} | " + " | ".join(cells) + " |")

    report = "\n".join(lines) + "\n"
    with open(os.path.join(REPORT_DIR, "metrics.md"), "w") as fh:
        fh.write(report)

    print("\n" + report)
    print(f"Per-image CSV -> {csv_path}")
    print(f"Report        -> {os.path.join(REPORT_DIR, 'metrics.md')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default="data/eval/images")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()
    main(a.images_dir, a.limit, a.iou)
