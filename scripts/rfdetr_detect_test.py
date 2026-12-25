"""
scripts/rfdetr_detect_test.py
============================
Loads the Roboflow-trained RF-DETR checkpoint (models/weights.pt) and runs
detection on sample COCO val2017 images to verify it works end-to-end.

Prints boxes/classes/confidences and saves annotated images into
results/images/rfdetr_test/.

Usage:
    python scripts/rfdetr_detect_test.py [n_images]
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT   = PROJECT_ROOT / "models" / "weights.pt"
IMAGES_DIR   = PROJECT_ROOT / "datasets" / "coco_val2017"
OUT_DIR      = PROJECT_ROOT / "results" / "images" / "rfdetr_test"

N_IMAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def main() -> int:
    if not CHECKPOINT.exists():
        print(f"ERROR: checkpoint not found: {CHECKPOINT}")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    from rfdetr import RFDETR
    from rfdetr.variants import RFDETRSmall

    print("Loading RF-DETR checkpoint (first load may take a minute) ...")
    try:
        model = RFDETRSmall.from_checkpoint(str(CHECKPOINT))
    except Exception as exc:
        print(f"from_checkpoint on class failed ({exc}); falling back to constructor")
        model = RFDETRSmall(pretrain_weights=str(CHECKPOINT))

    images = sorted(IMAGES_DIR.glob("*.jpg"))[:N_IMAGES]
    for img_path in images:
        print(f"\nImage: {img_path.name}")
        detections = model.predict(str(img_path), threshold=0.5)

        boxes  = getattr(detections, "xyxy", None)
        clss   = getattr(detections, "class_id", None)
        confs  = getattr(detections, "confidence", None)
        labels = getattr(detections, "labels", None) or (
            getattr(model, "id2label", None) or getattr(model, "class_names", None))

        n = 0 if boxes is None else len(boxes)
        print(f"  detections: {n}")
        for i in range(n):
            cls_id = int(clss[i]) if clss is not None else -1
            name = None
            if labels:
                if isinstance(labels, dict):
                    name = labels.get(cls_id) or labels.get(str(cls_id))
                elif isinstance(labels, (list, tuple)) and 0 <= cls_id < len(labels):
                    name = labels[cls_id]
            conf = float(confs[i]) if confs is not None else float("nan")
            b = [round(float(v), 1) for v in boxes[i]]
            print(f"    cls={cls_id} ({name}) conf={conf:.2f} box={b}")

        # Save annotated copy when the library exposes an annotate helper
        try:
            annotated = model.annotate(str(img_path), detections)
            if annotated is not None:
                out_path = OUT_DIR / img_path.name
                annotated.save(str(out_path))
                print(f"  saved -> {out_path}")
        except Exception as exc:  # annotate is optional
            print(f"  (annotate skipped: {type(exc).__name__})")

    print("\nRF-DETR checkpoint verified OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
