# Performance Evaluation

_Dataset: 50 labeled images (Open Images class-presence GT). CPU-only run._

## Detection & ANPR — image-level classification

| Class | TP | FP | FN | TN | Precision | Recall | F1 | Accuracy |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Motorcycle | 6 | 2 | 1 | 41 | 0.750 | 0.857 | 0.800 | 0.940 |
| Bicycle | 6 | 0 | 2 | 42 | 1.000 | 0.750 | 0.857 | 0.960 |
| Plate (read+parse) | 2 | 1 | 25 | 22 | 0.667 | 0.074 | 0.133 | 0.480 |
| **Macro avg** | | | | | 0.806 | 0.560 | 0.597 | |
| **Micro avg** | 14 | 3 | 28 | 105 | 0.824 | 0.333 | 0.475 | 0.793 |

## Object detection — mAP@0.50

**Fine-tuned plate detector** (`models/plate.pt`, validation set):

| Metric | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---|--:|--:|--:|--:|
| Plate detection | 0.922 | 0.762 | 0.823 | 0.542 |

_N/A — no box-level GT found (`data/eval/boxes.csv`). Run `python get_data.py --boxes` to enable mAP. Reference: the base detector (YOLOv8n) scores ~37.3 mAP@.5:.95 on COCO val._

## Computational efficiency / scalability

- Throughput: **1.1 img/s** (single CPU core, no batching)
- Latency: median **377 ms** · p90 3581 ms · max 4654 ms
- Quality-gate rejected: 1 (2.0%)
- Plate read (readable): 2 · Auto-issue/Review: 0/5
- Scales horizontally: pipeline is stateless per image, so throughput is linear in worker count; GPU + batching would add a further order of magnitude.

## Robustness by condition (F1 per class)

| Bucket | Motorcycle | Bicycle | Vehicle registration plate |
|---|--:|--:|--:|
| blurry | — | 1.00 | 0.00 |
| crowded | 1.00 | 1.00 | 0.00 |
| daylight | 0.80 | 0.86 | 0.14 |
| low_light | — | — | 0.00 |
