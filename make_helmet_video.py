"""Generate a deterministic NO-HELMET demo clip from real rider photos.

The bundled traffic clip (car-detection.mp4) is 768x432 with ~30px-tall riders — too small for
any helmet model to read. This script stitches a few high-res photos of real riders WITHOUT
helmets into a short video so the video-mode helmet detector has something it can actually see.

Each photo is held for a couple of seconds with a slow zoom, which (a) gives ByteTrack motion to
form stable track IDs and (b) keeps the rider large in frame. Run, then load the output in the
Streamlit "Video (tracking)" tab — the ⛑️ no_helmet chip should light up.
"""
import os

import cv2
import numpy as np

# Photos verified to produce no-helmet detections through the full pipeline.
SRC = [
    "data/helmet_demo/Motorcyclists_waiting_in_traffic.jpg",
    "data/helmet_demo/A_mother_and_child_on_a_motorbike.jpg",
]
OUT = "outputs/demo_helmet_src.mp4"
FPS = 12
W, H = 960, 540          # fixed canvas — VideoWriter needs a constant frame size
HOLD_FRAMES = 36         # ~3s per photo
ZOOM = 0.12              # total zoom-in across the hold, for gentle motion


def _fit(img):
    """Resize-and-letterbox a photo onto the WxH canvas, preserving aspect ratio."""
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    rw, rh = int(w * s), int(h * s)
    canvas = np.zeros((H, W, 3), np.uint8)
    resized = cv2.resize(img, (rw, rh))
    y0, x0 = (H - rh) // 2, (W - rw) // 2
    canvas[y0:y0 + rh, x0:x0 + rw] = resized
    return canvas


def main():
    os.makedirs("outputs", exist_ok=True)
    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    for path in SRC:
        img = cv2.imread(path)
        if img is None:
            print(f"skip (not found): {path}")
            continue
        base = _fit(img)
        for i in range(HOLD_FRAMES):
            # progressive zoom-in: crop a shrinking centred window, then scale back up
            z = 1.0 + ZOOM * (i / (HOLD_FRAMES - 1))
            cw, ch = int(W / z), int(H / z)
            x0, y0 = (W - cw) // 2, (H - ch) // 2
            frame = cv2.resize(base[y0:y0 + ch, x0:x0 + cw], (W, H))
            writer.write(frame)

    writer.release()
    print(f"wrote {OUT}  ({W}x{H} @ {FPS}fps, {len(SRC)} clips)")


if __name__ == "__main__":
    main()
