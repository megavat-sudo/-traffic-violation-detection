"""Build a YOLO-format plate-DETECTION dataset from Open Images (Stage 1 of the ANPR roadmap).

Exports images + bbox labels for the single class 'license_plate' to data/plate_yolo/, ready for
`yolo train`. No credentials needed.

Usage:
  python get_plate_data.py --max 2000
"""
from __future__ import annotations
import argparse


def main(max_samples: int):
    import fiftyone as fo
    import fiftyone.zoo as foz
    from fiftyone import ViewField as F

    CLASS = "Vehicle registration plate"
    samples = []
    # validation + test have small metadata files (train's is ~1.5GB) — combine them for volume
    parts = []
    for split, cap in (("validation", int(max_samples * 0.6)), ("test", max_samples - int(max_samples * 0.6))):
        ds = foz.load_zoo_dataset(
            "open-images-v7", split=split, label_types=["detections"],
            classes=[CLASS], max_samples=cap, shuffle=True,
            dataset_name=f"plate-{split}-{cap}",
        )
        parts.append(ds)

    # merge into one dataset
    full = fo.Dataset(name=f"plate-merged-{max_samples}")
    for ds in parts:
        full.add_samples(ds)

    # find the Detections field and keep only plate boxes
    det_field = None
    s0 = full.first()
    for fname in s0.field_names:
        if isinstance(s0[fname], fo.core.labels.Detections):
            det_field = fname
            break
    if det_field is None:
        raise SystemExit("no detections field found")

    view = full.filter_labels(det_field, F("label") == CLASS)
    print(f"Exporting {len(view)} images (field='{det_field}') to data/plate_yolo ...")
    view.export(
        export_dir="data/plate_yolo",
        dataset_type=fo.types.YOLOv5Dataset,
        label_field=det_field,
        classes=[CLASS],
        split="train",
    )
    print("Done -> data/plate_yolo (images/, labels/, dataset.yaml)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=2000)
    main(ap.parse_args().max)
