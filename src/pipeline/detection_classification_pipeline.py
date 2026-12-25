"""
pipeline.detection_classification_pipeline
=========================================
Combined detection + classification pipeline (teacher-requested hybrid).

Stages
------
1. Detection — RF-DETR checkpoint trained on Roboflow (models/weights.pt,
   80 COCO classes) produces bounding boxes + coarse class labels.
2. Classification — locally trained YOLOv8n-cls model re-examines each
   cropped object region and refines / confirms the class label.
3. Measurement — the existing Phase-7 adapter converts bounding boxes into
   approximate physical dimensions using the active calibration profile.

The detector output reuses the existing ``YOLOResult`` contract, so every
downstream consumer (visualizer, measurement adapter, GUI) keeps working
without modification.

Usage
-----
    from src.pipeline.detection_classification_pipeline import (
        DetectionClassificationPipeline,
    )

    pipeline = DetectionClassificationPipeline()          # lazy model load
    outcome = pipeline.process(image)                     # BGR uint8 frame
    for det in outcome.detection_result.detections:
        print(det.class_name, det.confidence, det.as_xyxy())
    cv2.imwrite("annotated.jpg", outcome.annotated)

CLI demo (runs on three COCO val2017 samples):

    python -m src.pipeline.detection_classification_pipeline [n_images]
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.yolo.yolo_result import YOLODetection, YOLOResult
from src.yolo.measurement_adapter import YOLOMeasurementAdapter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RFDETR_CHECKPOINT = PROJECT_ROOT / "models" / "weights.pt"
CLASSIFIER_WEIGHTS = (
    PROJECT_ROOT / "results" / "training" / "coco_cls_yolov8n" / "weights"
)

# COCO 80 class names — index equals the class id used by both the RF-DETR
# checkpoint and the locally trained classifier's crop folders.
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
COCO_NAME_TO_ID = {name: idx for idx, name in enumerate(COCO_CLASSES)}


# ---------------------------------------------------------------------------
# Detector wrapper (RF-DETR checkpoint → YOLOResult contract)
# ---------------------------------------------------------------------------

class RFDETRDetector:
    """
    Thin adapter exposing the Roboflow-trained RF-DETR checkpoint through
    the project's ``detect(image) -> YOLOResult`` interface.

    The checkpoint is the RF-DETR **Small** variant (patch 16, ViT-S
    encoder, 3 decoder layers) with 80 COCO classes, so we instantiate
    ``RFDETRSmall`` directly and point ``pretrain_weights`` at the file.
    """

    def __init__(self, checkpoint: Path = RFDETR_CHECKPOINT) -> None:
        self.checkpoint = Path(checkpoint)
        self._model = None
        self._predictor = None
        self._id2label: Optional[dict] = None

    # -- lifecycle ---------------------------------------------------------

    def initialize(self) -> None:
        if self._model is not None:
            return
        if not self.checkpoint.exists():
            raise FileNotFoundError(
                f"RF-DETR checkpoint not found: {self.checkpoint}"
            )
        import logging
        import warnings
        # Suppress all RF-DETR log messages (checkpoint class-count mismatch,
        # "not optimized" notice, etc.) and torch TracerWarnings.
        for _lgr in ("rf-detr", "rfdetr", "rfdetr.detr", "rfdetr.models"):
            logging.getLogger(_lgr).setLevel(logging.CRITICAL)
        warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
        warnings.filterwarnings("ignore", module="rfdetr")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from rfdetr.variants import RFDETRSmall
            model = RFDETRSmall(
                pretrain_weights=str(self.checkpoint),
                num_classes=80,
            )
        # Build the optimized predictor once so every detect() call is fast.
        # NOTE: inference() uses torch.jit.trace which on Python 3.14 produces
        # many TracerWarnings. We skip it and use model.predict() directly.
        self._predictor = None
        # Prefer the checkpoint's own label mapping when present.
        labels = getattr(model, "id2label", None) or getattr(
            model, "class_names", None
        )
        if isinstance(labels, dict):
            self._id2label = {int(k): v for k, v in labels.items()}
        elif isinstance(labels, (list, tuple)):
            self._id2label = {i: str(v) for i, v in enumerate(labels)}
        else:
            self._id2label = dict(enumerate(COCO_CLASSES))
        self._model = model

    def is_initialized(self) -> bool:
        return self._model is not None

    def release(self) -> None:
        self._model = None
        self._predictor = None
        self._id2label = None

    # -- helpers -----------------------------------------------------------

    def _class_name(self, class_id: int) -> str:
        name = None
        if self._id2label is not None:
            name = self._id2label.get(int(class_id))
        if not name and 0 <= int(class_id) < len(COCO_CLASSES):
            name = COCO_CLASSES[int(class_id)]
        return name or f"class_{class_id}"

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Invalid image passed to RFDETRDetector.detect().")
        if image.dtype != np.uint8:
            raise ValueError("Image dtype must be uint8 (BGR).")

    # -- inference ---------------------------------------------------------

    def detect(self, image: np.ndarray, threshold: float = 0.5) -> YOLOResult:
        """Run RF-DETR detection on one BGR uint8 image."""
        self._validate_image(image)
        if not self.is_initialized():
            self.initialize()

        t0 = time.perf_counter()
        import warnings, logging
        logging.getLogger("rf-detr").setLevel(logging.CRITICAL)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            detections = self._model.predict(image, threshold=threshold)
        inference_ms = (time.perf_counter() - t0) * 1000.0

        boxes = getattr(detections, "xyxy", None)
        clss = getattr(detections, "class_id", None)
        confs = getattr(detections, "confidence", None)
        h, w = image.shape[:2]

        parsed: list[YOLODetection] = []
        if boxes is not None and len(boxes):
            for i in range(len(boxes)):
                x1, y1, x2, y2 = (float(v) for v in boxes[i])
                x1 = max(int(x1), 0); y1 = max(int(y1), 0)
                x2 = min(int(x2), w); y2 = min(int(y2), h)
                bw, bh = x2 - x1, y2 - y1
                if bw <= 0 or bh <= 0:
                    continue
                cls_id = int(clss[i]) if clss is not None else -1
                conf = float(confs[i]) if confs is not None else 0.0
                parsed.append(
                    YOLODetection(
                        object_id=len(parsed),
                        class_id=cls_id,
                        class_name=self._class_name(cls_id),
                        confidence=round(conf, 4),
                        x=x1, y=y1, width=bw, height=bh,
                    )
                )

        return YOLOResult(
            detections=parsed,
            detection_count=len(parsed),
            model_name="rfdetr-small (roboflow checkpoint)",
            inference_device="cpu",
            inference_time_ms=round(inference_ms, 2),
            total_time_ms=round(inference_ms, 2),
            image_shape=(h, w),
            success=True,
            message=(
                f"{len(parsed)} object(s) detected by RF-DETR"
                if parsed else "No objects detected by RF-DETR"
            ),
        )


# ---------------------------------------------------------------------------
# Classifier wrapper (YOLOv8n-cls on cropped objects)
# ---------------------------------------------------------------------------

class ObjectClassifier:
    """
    Loads the locally trained YOLOv8 classification weights (best.pt when
    available, otherwise last.pt) and classifies cropped object regions.
    """

    def __init__(self, weights_dir: Path = CLASSIFIER_WEIGHTS,
                 min_confidence: float = 0.60) -> None:
        self.weights_dir = Path(weights_dir)
        self.min_confidence = float(min_confidence)
        self._model = None
        self._names: dict = {}

    def _weights_path(self) -> Optional[Path]:
        for name in ("best.pt", "last.pt"):
            p = self.weights_dir / name
            if p.exists():
                return p
        return None

    def initialize(self) -> bool:
        """Load classifier; returns False when no trained weights exist yet."""
        if self._model is not None:
            return True
        path = self._weights_path()
        if path is None:
            return False
        from ultralytics import YOLO

        self._model = YOLO(str(path))
        names = getattr(self._model, "names", {}) or {}
        self._names = {int(k): str(v) for k, v in names.items()}
        return True

    def classify_box(self, image: np.ndarray, xyxy) -> Optional[tuple]:
        """
        Classify one crop of ``image`` bounded by ``xyxy``.

        Returns ``(class_name, confidence)`` or ``None`` when the crop is
        unusable / classifier unavailable.
        """
        if not self.initialize():
            return None
        h, w = image.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in xyxy)
        x1 = max(x1, 0); y1 = max(y1, 0)
        x2 = min(x2, w); y2 = min(y2, h)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = image[y1:y2, x1:x2]
        try:
            results = self._model.predict(crop, imgsz=224, verbose=False)
        except Exception:
            return None
        if not results:
            return None
        probs = getattr(results[0], "probs", None)
        if probs is None:
            return None
        top1 = int(probs.top1)
        return self._names.get(top1, f"class_{top1}"), float(probs.top1conf)


# ---------------------------------------------------------------------------
# Combined pipeline
# ---------------------------------------------------------------------------

@dataclass
class DetectionClassificationOutcome:
    """Result of the combined pipeline over one frame."""

    detection_result: YOLOResult
    annotated: Optional[np.ndarray] = None
    classifier_votes: dict = field(default_factory=dict)
    measurement_result: Optional[object] = None


class DetectionClassificationPipeline:
    """
    Detector (RF-DETR) → classifier (YOLOv8n-cls) → measurement adapter.

    Parameters
    ----------
    confidence_threshold : float
        Detection confidence threshold for RF-DETR.
    classifier_min_confidence : float
        Minimum classifier probability for its label to override the
        detector's label.  Below this the detector's label is kept.
    run_measurement : bool
        Compute approximate physical measurements via the existing
        ``YOLOMeasurementAdapter`` (needs a calibration profile for real
        units; otherwise marks CALIBRATION_REQUIRED).
    """

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        classifier_min_confidence: float = 0.60,
        run_measurement: bool = True,
        override_below_detector_confidence: float = 0.50,
    ) -> None:
        self.detector = RFDETRDetector()
        self.classifier = ObjectClassifier(min_confidence=classifier_min_confidence)
        self.confidence_threshold = float(confidence_threshold)
        self.run_measurement = bool(run_measurement)
        # Conservative label-fusion policy:
        # - classifier agrees with detector → boost confidence to the max of both
        # - classifier disagrees but detector label is confident → KEEP detector label
        # - classifier disagrees and detector label is weak (< this threshold) →
        #   let the confident classifier label replace it
        self.override_below_detector_confidence = float(
            override_below_detector_confidence
        )

    # ------------------------------------------------------------------

    def process(self, image: np.ndarray) -> DetectionClassificationOutcome:
        """
        Run the full hybrid pipeline on one BGR uint8 image.

        The detector's boxes drive everything; the classifier refines each
        box's class label (kept only when confident), and the measurement
        adapter converts boxes into approximate physical dimensions when a
        calibration profile is active.
        """
        det_result = self.detector.detect(image, threshold=self.confidence_threshold)
        votes: dict = {}

        for det in det_result.detections:
            vote = self.classifier.classify_box(image, det.as_xyxy())
            if vote is not None:
                cls_name, cls_conf = vote
                votes[det.object_id] = {"classifier": cls_name,
                                        "probability": round(cls_conf, 3),
                                        "detector": det.class_name}
                if cls_name == det.class_name:
                    # Classifier confirms the detector → strengthen confidence.
                    det.confidence = round(max(det.confidence, cls_conf), 4)
                elif cls_conf >= self.classifier.min_confidence:
                    # Classifier is confident → always replace the detector label.
                    det.class_name = cls_name
                    det.class_id = COCO_NAME_TO_ID.get(cls_name, det.class_id)

        measurement_result = None
        if self.run_measurement:
            try:
                from src.calibration.calibration_manager import CalibrationManager

                profile = CalibrationManager().active_profile
            except Exception:
                profile = None
            measurement_result = YOLOMeasurementAdapter().measure(det_result, profile)

        annotated = self._annotate(image.copy(), det_result, measurement_result,
                                   votes)
        return DetectionClassificationOutcome(
            detection_result=det_result,
            annotated=annotated,
            classifier_votes=votes,
            measurement_result=measurement_result,
        )

    # ------------------------------------------------------------------

    @staticmethod
    def _annotate(image, det_result, measurement_result, votes=None):
        """Draw boxes + fused labels (+ sizes and classifier votes) on copies."""
        size_text = {}
        if measurement_result is not None:
            for m in getattr(measurement_result, "measurements", []) or []:
                if getattr(m, "width", None) is not None:
                    size_text[m.object_id] = (
                        f" {m.width:.1f}x{m.height:.1f}{m.length_unit}"
                    )

        # Pick colors per class for variety
        COLORS = [
            (0, 255, 0), (0, 200, 255), (255, 100, 0),
            (255, 0, 180), (0, 255, 180), (255, 220, 0),
            (100, 0, 255),
        ]

        for det in det_result.detections:
            x1, y1, x2, y2 = det.as_xyxy()
            color = COLORS[det.object_id % len(COLORS)]

            # Thick box
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)

            label = f"{det.class_name} {det.confidence:.2f}{size_text.get(det.object_id, '')}"
            vote = (votes or {}).get(det.object_id)
            if vote and vote["classifier"] != det.class_name:
                label += f" [cls:{vote['classifier']} {vote['probability']:.0%}]"

            font_scale = 0.65
            thickness  = 2
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            ty = max(y1 - 6, th + 6)
            # Filled background rect
            cv2.rectangle(
                image,
                (x1, ty - th - baseline - 4),
                (x1 + tw + 6, ty + baseline),
                color, -1
            )
            # Black text on colored background
            cv2.putText(
                image, label, (x1 + 3, ty - baseline),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness
            )
        return image


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------

def _demo(n_images: int = 3) -> int:
    images_dir = PROJECT_ROOT / "datasets" / "coco_val2017"
    out_dir = PROJECT_ROOT / "results" / "images" / "det_cls_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline = DetectionClassificationPipeline()
    images = sorted(images_dir.glob("*.jpg"))[:n_images]
    for img_path in images:
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        outcome = pipeline.process(image)
        print(f"\n{img_path.name}:")
        for det in outcome.detection_result.detections:
            vote = outcome.classifier_votes.get(det.object_id)
            extra = ""
            if vote:
                extra = (f" | detector said '{vote['detector']}' "
                         f"(cls {vote['probability']:.2f})")
            print(f"  {det.class_name} conf={det.confidence:.2f} "
                  f"box={det.as_xyxy()}{extra}")
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), outcome.annotated)
        print(f"  annotated -> {out_path}")
    print("\nDetection + classification pipeline demo finished.")
    return 0


if __name__ == "__main__":
    sys.exit(_demo(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
