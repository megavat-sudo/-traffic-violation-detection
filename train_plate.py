"""Stage 1 of the ANPR roadmap: fine-tune a YOLOv8n license-plate DETECTOR.

Takes the YOLO dataset from get_plate_data.py, carves out a validation split, and fine-tunes a
COCO-pretrained yolov8n on Apple-GPU (MPS) if available. Aggressive augmentation per the roadmap
(brightness, blur, perspective) helps generalise across cameras/angles.

Output: models/plate.pt  (the pipeline auto-activates two-stage ANPR once this exists).

Usage:
  python train_plate.py --epochs 40 --imgsz 480
"""
from __future__ import annotations
import argparse
import os
import random
import shutil

DATA = "data/plate_yolo"


def make_val_split(frac: float = 0.15):
    img_tr = os.path.join(DATA, "images/train")
    lbl_tr = os.path.join(DATA, "labels/train")
    img_va = os.path.join(DATA, "images/val")
    lbl_va = os.path.join(DATA, "labels/val")
    if os.path.isdir(img_va) and os.listdir(img_va):
        return  # already split
    os.makedirs(img_va, exist_ok=True)
    os.makedirs(lbl_va, exist_ok=True)
    imgs = [f for f in os.listdir(img_tr) if f.lower().endswith((".jpg", ".png"))]
    random.Random(42).shuffle(imgs)
    val = imgs[:max(1, int(len(imgs) * frac))]
    for f in val:
        stem = os.path.splitext(f)[0]
        shutil.move(os.path.join(img_tr, f), os.path.join(img_va, f))
        lt = os.path.join(lbl_tr, stem + ".txt")
        if os.path.exists(lt):
            shutil.move(lt, os.path.join(lbl_va, stem + ".txt"))
    print(f"val split: {len(val)} images")


def write_yaml():
    path = os.path.join(DATA, "data.yaml")
    with open(path, "w") as fh:
        fh.write(f"path: {os.path.abspath(DATA)}\n"
                 "train: images/train\nval: images/val\n"
                 "names:\n  0: license_plate\n")
    return path


def main(epochs: int, imgsz: int):
    import torch
    from ultralytics import YOLO

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    make_val_split()
    data_yaml = write_yaml()
    print(f"Training on device={device}, epochs={epochs}, imgsz={imgsz}")

    model = YOLO("yolov8n.pt")
    model.train(
        data=data_yaml, epochs=epochs, imgsz=imgsz, device=device, batch=16,
        lr0=1e-3, cos_lr=True, patience=10,
        # roadmap augmentation: lighting + geometric + blur-like
        hsv_v=0.5, degrees=8, perspective=0.0005, translate=0.1, scale=0.4,
        fliplr=0.0,  # plates are not horizontally symmetric — don't mirror
        project="runs", name="plate", exist_ok=True, verbose=True,
    )
    os.makedirs("models", exist_ok=True)
    best = "runs/plate/weights/best.pt"
    if os.path.exists(best):
        shutil.copy(best, "models/plate.pt")
        print("Saved -> models/plate.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=480)
    a = ap.parse_args()
    main(a.epochs, a.imgsz)
