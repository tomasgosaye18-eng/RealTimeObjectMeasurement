"""
scripts/download_coco_annotations.py
=====================================
Downloads COCO val2017 annotations (instances_val2017.json) and converts
them to YOLO format (.txt label files) for each image in coco_val2017/.

Steps:
  1. Download annotations zip from COCO servers (~250MB)
  2. Extract instances_val2017.json
  3. Convert every annotation to YOLO format  (class cx cy w h  — normalised)
  4. Write one .txt file per image into datasets/coco_val2017_labels/
  5. Report summary
"""

import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT   = Path(__file__).resolve().parent.parent
IMAGES_DIR     = PROJECT_ROOT / "datasets" / "coco_val2017"
LABELS_DIR     = PROJECT_ROOT / "datasets" / "coco_val2017_labels"
ANNOT_DIR      = PROJECT_ROOT / "datasets" / "coco_annotations"
ZIP_PATH       = ANNOT_DIR / "annotations_trainval2017.zip"
JSON_PATH      = ANNOT_DIR / "annotations" / "instances_val2017.json"

ANNOT_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# COCO download URL
# ---------------------------------------------------------------------------
URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def download_with_progress(url: str, dest: Path) -> None:
    """Download *url* to *dest* showing a progress bar."""
    if dest.exists():
        print(f"[skip] Already downloaded: {dest.name}")
        return

    print(f"Downloading annotations zip (~250 MB) …")
    print(f"  URL : {url}")
    print(f"  Dest: {dest}")

    def _progress(block_count, block_size, total_size):
        downloaded = block_count * block_size
        if total_size > 0:
            pct = min(downloaded / total_size * 100, 100)
            bar = "#" * int(pct / 2)
            sys.stdout.write(f"\r  [{bar:<50}] {pct:5.1f}%  {downloaded/1e6:6.1f}/{total_size/1e6:.1f} MB")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print("\nDownload complete.")


def extract_json(zip_path: Path, json_path: Path) -> None:
    """Extract only instances_val2017.json from the zip."""
    if json_path.exists():
        print(f"[skip] Already extracted: {json_path.name}")
        return

    print("Extracting instances_val2017.json …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        target = "annotations/instances_val2017.json"
        zf.extract(target, path=zip_path.parent)
    print("Extraction complete.")


def convert_to_yolo(json_path: Path, images_dir: Path, labels_dir: Path) -> None:
    """Convert COCO JSON annotations to per-image YOLO .txt files."""
    print("Loading JSON …")
    with open(json_path, "r") as f:
        data = json.load(f)

    # Build lookup: image_id -> filename
    id_to_file = {img["id"]: img["file_name"] for img in data["images"]}
    # Build lookup: image_id -> (width, height)
    id_to_size = {img["id"]: (img["width"], img["height"]) for img in data["images"]}

    # Only process images that actually exist in our images_dir
    existing = {p.name for p in images_dir.glob("*.jpg")}
    print(f"  Images on disk : {len(existing)}")
    print(f"  Annotations    : {len(data['annotations'])}")

    written   = 0
    skipped   = 0
    no_label  = 0

    # Group annotations by image_id
    from collections import defaultdict
    ann_by_image = defaultdict(list)
    for ann in data["annotations"]:
        # skip crowd annotations
        if ann.get("iscrowd", 0):
            continue
        ann_by_image[ann["image_id"]].append(ann)

    for img_id, filename in id_to_file.items():
        if filename not in existing:
            skipped += 1
            continue

        anns = ann_by_image.get(img_id, [])
        if not anns:
            no_label += 1
            continue

        W, H = id_to_size[img_id]
        lines = []
        for ann in anns:
            cat_id = ann["category_id"] - 1   # COCO is 1-indexed → 0-indexed
            x, y, w, h = ann["bbox"]          # top-left x,y + width,height (pixels)
            # Convert to YOLO normalised centre format
            cx = (x + w / 2) / W
            cy = (y + h / 2) / H
            nw = w / W
            nh = h / H
            # Clamp to [0,1]
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))
            lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        label_file = labels_dir / (Path(filename).stem + ".txt")
        label_file.write_text("\n".join(lines))
        written += 1

        if written % 100 == 0:
            print(f"  Converted {written} label files …")

    print(f"\nDone.")
    print(f"  Label files written : {written}")
    print(f"  Images not in disk  : {skipped}")
    print(f"  Images with no ann  : {no_label}")
    print(f"  Labels saved to     : {labels_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    download_with_progress(URL, ZIP_PATH)
    extract_json(ZIP_PATH, JSON_PATH)
    convert_to_yolo(JSON_PATH, IMAGES_DIR, LABELS_DIR)
    print("\nAll done! Labels are ready in datasets/coco_val2017_labels/")
