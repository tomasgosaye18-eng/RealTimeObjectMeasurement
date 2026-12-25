"""
yolo
====
Phase 8 — YOLO deep learning integration for object detection.

This module integrates the Ultralytics YOLO framework with the existing
computer vision pipeline, providing deep-learning-based object detection
as an alternative to the Phase 5 contour-based approach.

YOLO adds semantic class recognition (person, car, etc.) that classical
computer vision cannot provide, while contour detection excels at
precise boundary extraction for measurement.

Public API
----------

Configuration
~~~~~~~~~~~~~
YOLOConfig
    Validated configuration dataclass for model path, thresholds,
    device selection, class filtering, and all inference parameters.

Result Structures
~~~~~~~~~~~~~~~~~
YOLODetection
    Single detected object with class label, confidence, and bounding box.
YOLOResult
    Complete detection outcome with timing, metadata, and status.

Detection
~~~~~~~~~
YOLODetector
    Main detection engine — load model, run inference, return results.
InferenceEngine
    High-level coordinator for image/video/webcam inference workflows.

Device Management
~~~~~~~~~~~~~~~~~
DeviceManager
    Detects and resolves CPU/CUDA/MPS inference devices.

Visualization
~~~~~~~~~~~~~
YOLOVisualizer
    OpenCV-based annotation with bounding boxes, labels, and overlays.

Measurement Integration
~~~~~~~~~~~~~~~~~~~~~~~
YOLOMeasurementAdapter
    Converts YOLO bounding boxes into approximate physical measurements
    using Phase 6 calibration profiles.

Comparison
~~~~~~~~~~
DetectionComparator
    Side-by-side comparison of YOLO vs contour detection with IoU analysis.

Exceptions
~~~~~~~~~~
YOLOError
    Base exception for all YOLO module errors.
ModelLoadError
    Model file missing, corrupted, or incompatible.
InferenceError
    Inference failed during forward pass.
InvalidInputError
    Input image validation failed.
DeviceError
    Requested device unavailable.
ConfigurationError
    Invalid configuration parameter.

Usage Example
-------------

Basic Image Detection::

    from pathlib import Path
    import cv2
    from src.yolo import YOLOConfig, YOLODetector, YOLOVisualizer

    # Configure
    cfg = YOLOConfig(
        model_path=Path("models/yolov8n.pt"),
        confidence_threshold=0.5,
        allowed_classes=["person", "car"],
    )

    # Detect
    detector = YOLODetector(cfg)
    image = cv2.imread("photo.jpg")
    result = detector.detect(image)

    # Visualize
    vis = YOLOVisualizer()
    annotated = vis.draw(image, result)
    cv2.imshow("Detections", annotated)

    # Print results
    for det in result.detections:
        print(f"{det.class_name}: {det.confidence:.2f} @ "
              f"({det.x}, {det.y}, {det.width}×{det.height})")

Video Inference::

    from src.yolo import InferenceEngine

    engine = InferenceEngine(cfg)
    for frame_num, result, frame in engine.infer_video("clip.mp4"):
        print(f"Frame {frame_num}: {result.detection_count} objects")

Physical Measurement::

    from src.yolo import YOLOMeasurementAdapter
    from src.calibration import CalibrationManager

    adapter = YOLOMeasurementAdapter()
    cal_mgr = CalibrationManager()
    profile = cal_mgr.active_profile

    measurements = adapter.measure(result, profile)
    for m in measurements.measurements:
        if m.is_successful:
            print(f"Object {m.object_id}: {m.width:.2f}×{m.height:.2f} {m.length_unit}")

Comparison with Contour Detection::

    from src.yolo import DetectionComparator
    from src.detection import DetectionPipeline

    # Run both detectors
    yolo_result = yolo_detector.detect(image)
    contour_pipeline = DetectionPipeline()
    contour_result, _ = contour_pipeline.process_frame(image)

    # Compare
    comparator = DetectionComparator()
    summary = comparator.compare(yolo_result, contour_result)
    print(f"YOLO: {summary['yolo_count']}, Contour: {summary['contour_count']}")
    print(f"Average IoU: {summary['avg_iou']}")

    # Side-by-side visualization
    combined = comparator.draw_comparison(image, yolo_result, contour_result)
    cv2.imshow("Comparison", combined)

Notes
-----
- YOLO requires the ``ultralytics`` package: ``pip install ultralytics>=8.1.0``
- Pretrained weights must be downloaded separately or via ``allow_download=True``
- YOLO bounding boxes are approximate — precise measurements require
  contour segmentation from Phase 5
- Class filtering, confidence thresholds, and device selection are all
  configurable via ``YOLOConfig``
"""

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
from src.yolo.exceptions import (
    YOLOError,
    ModelLoadError,
    InferenceError,
    InvalidInputError,
    DeviceError,
    ConfigurationError,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
from src.yolo.yolo_config import YOLOConfig

# ---------------------------------------------------------------------------
# Result structures
# ---------------------------------------------------------------------------
from src.yolo.yolo_result import YOLODetection, YOLOResult

# ---------------------------------------------------------------------------
# Core detection
# ---------------------------------------------------------------------------
from src.yolo.yolo_detector import YOLODetector
from src.yolo.inference_engine import InferenceEngine

# ---------------------------------------------------------------------------
# Device management
# ---------------------------------------------------------------------------
from src.yolo.device_manager import DeviceManager

# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
from src.yolo.yolo_visualizer import YOLOVisualizer

# ---------------------------------------------------------------------------
# Measurement integration
# ---------------------------------------------------------------------------
from src.yolo.measurement_adapter import YOLOMeasurementAdapter

# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
from src.yolo.detection_comparator import DetectionComparator

# ---------------------------------------------------------------------------
# Internal modules (not re-exported but documented for reference)
# ---------------------------------------------------------------------------
# from src.yolo.model_loader import ModelLoader          # used internally by YOLODetector
# from src.yolo.yolo_model import YOLOModel              # used internally by YOLODetector
# from src.yolo.class_filter import ClassFilter          # used internally by YOLODetector

__all__ = [
    # Exceptions
    "YOLOError",
    "ModelLoadError",
    "InferenceError",
    "InvalidInputError",
    "DeviceError",
    "ConfigurationError",
    # Configuration
    "YOLOConfig",
    # Result structures
    "YOLODetection",
    "YOLOResult",
    # Detection
    "YOLODetector",
    "InferenceEngine",
    # Device management
    "DeviceManager",
    # Visualization
    "YOLOVisualizer",
    # Measurement integration
    "YOLOMeasurementAdapter",
    # Comparison
    "DetectionComparator",
]
