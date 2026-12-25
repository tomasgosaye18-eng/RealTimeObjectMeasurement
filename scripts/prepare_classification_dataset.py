"""
scripts/prepare_classification_dataset.py
=========================================
Builds a pure CLASSIFICATION dataset from the COCO val2017 images + YOLO labels.

For every annotated object (bounding box) the object region is cropped out of
the source image and saved into a per-class folder, split into train/val:

    datasets/classification/train/<class_name>/<id>.jpg
    datasets/classification/val/<class_name>/<id>.jpg

Classes with fewer than MIN_IMAGES_PER_CLASS samples are skipped so the
classifier does not have near-empty classes.

Run:
    python scripts/prepare_classification_dataset.py
"""

import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR   = PROJECT_ROOT / "datasets" / "coco_val2017"
OUT_DIR      = PROJECT_ROOT / "datasets" / "classification"
TRAIN_DIR    = OUT_DIR / "train"
VAL_DIR      = OUT_DIR / "val"

# ---------------------------------------------------------------------------
# COCO 80 class names (index = label id in the .txt files)
# ---------------------------------------------------------------------------
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

MIN_SIDE_PIXELS   = 24     # skip crops smaller than this (too small to classify)
MIN_IMAGES_PER_CLASS = 20   # classes with fewer samples are skipped entirely
VAL_FRACTION     = 0.2
SEED             = 42


def parse_label_file(path: Path):
    """Yield (class_id, cx, cy, w, h) tuples from a YOLO label file."""
    lines = path.read_text().strip().splitlines()
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        cls, cx, cy, w, h = (float(p) for p in parts)
        yield int(cls), cx, cy, w, h


def main() -> None:
    random.seed(SEED)

    # Start from a clean output folder (retry — Windows file locks can
    # transiently make rmtree fail while an antivirus/indexer scans files)
    if OUT_DIR.exists():
        for attempt in range(5):
            try:
                shutil.rmtree(OUT_DIR, ignore_errors=True)
                if not OUT_DIR.exists():
                    break
            except OSError:
                pass
            import time
            time.sleep(2)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(IMAGES_DIR.glob("*.jpg"))
    print(f"Source images : {len(images)}")

    # First pass — count usable boxes per class so we can filter rare classes
    counts: Counter = Counter()
    for img_path in images:
        lbl = IMAGES_DIR / (img_path.stem + ".txt")
        if not lbl.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        for cls, cx, cy, w, h in parse_label_file(lbl):
            bw, bh = w * W, h * H
            if bw < MIN_SIDE_PIXELS or bh < MIN_SIDE_PIXELS:
                continue
            counts[cls] += 1

    keep_classes = sorted(c for c, n in counts.items()
                          if n >= MIN_IMAGES_PER_CLASS and c < len(COCO_CLASSES))
    print(f"Classes kept  : {len(keep_classes)} "
          f"(dropped {len(counts) - len(keep_classes)} rare/tiny classes)")
    for c in keep_classes:
        print(f"  {COCO_CLASSES[c]:<18} {counts[c]} crops")

    # Second pass — crop and save
    saved_per_class: Counter = Counter()
    crop_id = 0
    for img_path in images:
        lbl = IMAGES_DIR / (img_path.stem + ".txt")
        if not lbl.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]

        for cls, cx, cy, w, h in parse_label_file(lbl):
            if cls not in keep_classes:
                continue
            bw, bh = w * W, h * H
            if bw < MIN_SIDE_PIXELS or bh < MIN_SIDE_PIXELS:
                continue

            x1 = max(int((cx - w / 2) * W), 0)
            y1 = max(int((cy - h / 2) * H), 0)
            x2 = min(int((cx + w / 2) * W), W)
            y2 = min(int((cy + h / 2) * H), H)
            if x2 - x1 < MIN_SIDE_PIXELS or y2 - y1 < MIN_SIDE_PIXELS:
                continue

            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            split = "val" if random.random() < VAL_FRACTION else "train"
            class_dir = OUT_DIR / split / COCO_CLASSES[cls]
            class_dir.mkdir(parents=True, exist_ok=True)
            crop_path = class_dir / f"{img_path.stem}_{crop_id}.jpg"
            cv2.imwrite(str(crop_path), crop)

            crop_id += 1
            saved_per_class[cls] += 1

        if crop_id % 500 == 0 and crop_id:
            print(f"  saved {crop_id} crops so far ...")

    print(f"\nTotal crops saved : {crop_id}")
    print(f"  train : {sum(1 for p in TRAIN_DIR.rglob('*.jpg'))} images")
    print(f"  val   : {sum(1 for p in VAL_DIR.rglob('*.jpg'))} images")
    print(f"Output : {OUT_DIR}")


if __name__ == "__main__":
    sys.exit(main())
