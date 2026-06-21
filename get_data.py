"""Download a labeled evaluation set from Google Open Images (no credentials needed).

Pulls images containing the classes relevant to our prototype — Helmet, Motorcycle, and
Vehicle registration plate — together with their bounding-box labels, then writes:
  data/eval/images/<id>.jpg
  data/eval/labels.csv   (image_id, gt_classes)   <- ground-truth class presence per image

Usage:
  python get_data.py --max 10000            # full set
  python get_data.py --max 50               # quick validation sample
"""
from __future__ import annotations
import argparse
import csv
import os
import shutil

# Open Images class names relevant to our three built violations
CLASSES = ["Helmet", "Motorcycle", "Vehicle registration plate", "Bicycle"]
OUT_DIR = "data/eval"


def main(max_samples: int, split: str):
    import fiftyone as fo
    import fiftyone.zoo as foz

    print(f"Downloading up to {max_samples} Open Images '{split}' samples for {CLASSES} ...")
    ds = foz.load_zoo_dataset(
        "open-images-v7",
        split=split,
        label_types=["detections"],
        classes=CLASSES,
        max_samples=max_samples,
        shuffle=True,
        dataset_name=f"oi-eval-{split}-{max_samples}",
    )

    img_dir = os.path.join(OUT_DIR, "images")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for s in ds:
        sid = os.path.splitext(os.path.basename(s.filepath))[0]
        dst = os.path.join(img_dir, f"{sid}.jpg")
        if not os.path.exists(dst):
            try:
                shutil.copy(s.filepath, dst)
            except Exception:
                continue
        present = set()
        for fname in s.field_names:                       # auto-detect the Detections field
            v = s[fname]
            if isinstance(v, fo.core.labels.Detections):
                for d in v.detections:
                    if d.label in CLASSES:
                        present.add(d.label)
        rows.append((sid, "|".join(sorted(present))))

    with open(os.path.join(OUT_DIR, "labels.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "gt_classes"])
        w.writerows(rows)

    print(f"\nDone. {len(rows)} images -> {img_dir}")
    print(f"Ground-truth manifest -> {os.path.join(OUT_DIR, 'labels.csv')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=10000)
    ap.add_argument("--split", default="train", choices=["train", "validation", "test"])
    main(*vars(ap.parse_args()).values())
