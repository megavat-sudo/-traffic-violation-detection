"""Generate a deterministic parking-demo clip from a single car image.

Phase 1 (enter): the scene pans so the car drives into the no-parking zone -> MOVING -> no timer.
Phase 2 (park):  the car holds still in the zone -> IMMOBILE -> duration timer -> violation.

This lets us demo the full ROI + immobility + timer logic offline, with no video download.
"""
import cv2
import numpy as np
from ultralytics import YOLO

SRC = "data/eval/images/5df8816356fc2b29.jpg"
OUT = "outputs/demo_parking_src.mp4"
FPS = 12


def main():
    import os
    os.makedirs("outputs", exist_ok=True)
    img = cv2.imread(SRC)
    h, w = img.shape[:2]
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))

    n1 = 18  # ~1.5s entering
    for i in range(n1):
        off = int((1 - i / (n1 - 1)) * 0.45 * w)          # car slides in from the right
        M = np.float32([[1, 0, off], [0, 1, 0]])
        writer.write(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
    for _ in range(78):                                    # ~6.5s parked
        writer.write(img.copy())
    writer.release()
    print(f"wrote {OUT}  ({w}x{h} @ {FPS}fps)")

    # ROI = a band around the parked car's bottom edge (where wheels meet the road)
    det = YOLO("yolov8n.pt").predict(img, classes=[2], conf=0.3, verbose=False)[0]
    if len(det.boxes) == 0:
        raise SystemExit("no car detected in source image")
    x1, y1, x2, y2 = (int(v) for v in det.boxes[0].xyxy[0])
    roi = [[x1 + 20, y2 - 25], [x2 - 20, y2 - 25], [x2 - 20, min(h - 1, y2 + 35)],
           [x1 + 20, min(h - 1, y2 + 35)]]
    print("ROI (no-parking zone) =", roi)
    np.save("outputs/demo_roi.npy", np.array(roi))


if __name__ == "__main__":
    main()
