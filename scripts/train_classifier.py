"""
scripts/train_classifier.py
===========================
Trains a YOLOv8n CLASSIFICATION model on the cropped COCO objects dataset
(datasets/classification/{train,val}/<class_name>/*.jpg).

Run AFTER scripts/prepare_classification_dataset.py has completed.

Usage:
    python scripts/train_classifier.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR   = PROJECT_ROOT / "datasets" / "classification"
MODEL_NAME = "yolov8n-cls.pt"          # nano classification backbone
OUT_DIR    = PROJECT_ROOT / "results" / "training"


def check_dataset() -> int:
    train_dir = DATA_DIR / "train"
    if not train_dir.exists():
        print(f"ERROR: {train_dir} not found.")
        print("Run scripts/prepare_classification_dataset.py first.")
        sys.exit(1)
    n_classes = len([d for d in train_dir.iterdir() if d.is_dir()])
    n_images  = len(list(train_dir.rglob("*.jpg")))
    print(f"Classes : {n_classes}")
    print(f"Train images : {n_images}")
    if n_classes == 0 or n_images == 0:
        print("ERROR: empty classification dataset.")
        sys.exit(1)
    return n_classes


def train() -> None:
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  YOLOv8n-cls training — cropped COCO objects")
    print("=" * 60)

    model = YOLO(MODEL_NAME)  # downloads pretrained weights on first run

    results = model.train(
        data=str(DATA_DIR),     # folder with train/ + val/ subfolders
        epochs=30,
        imgsz=224,              # classification standard input size
        batch=64,
        workers=4,
        project=str(OUT_DIR),
        name="coco_cls_yolov8n",
        exist_ok=True,
        verbose=True,
    )

    print("\nClassification training complete!")
    print(f"Best weights: {results.save_dir}/weights/best.pt")


if __name__ == "__main__":
    check_dataset()
    train()
