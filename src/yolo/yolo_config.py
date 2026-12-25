"""
yolo.yolo_config
----------------
Configuration dataclass for the YOLO deep learning integration module.

All YOLO inference parameters are defined here and validated at
construction time, following the same pattern as DetectionConfig,
MeasurementConfig, and CalibrationConfig in Phases 5–7.

The global ``settings`` singleton (config/settings.py) provides the
default model path and threshold values, so they can be overridden via
environment variables without touching source code.

Usage
-----
    from src.yolo import YOLOConfig

    # Defaults — reads from config/settings.py and .env
    cfg = YOLOConfig()

    # Custom overrides
    cfg = YOLOConfig(
        model_path=Path("models/yolov8s.pt"),
        confidence_threshold=0.4,
        device="cuda",
        allowed_classes=["person", "car"],
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

from config.settings import settings
from src.yolo.exceptions import ConfigurationError


# ---------------------------------------------------------------------------
# Valid constants
# ---------------------------------------------------------------------------

VALID_DEVICES: tuple = ("cpu", "cuda", "mps", "auto")
VALID_IMGSZ: tuple = (320, 416, 512, 608, 640, 736, 800, 1024, 1280)


# ---------------------------------------------------------------------------
# YOLOConfig
# ---------------------------------------------------------------------------

@dataclass
class YOLOConfig:
    """
    Configuration for YOLO model loading and inference.

    All parameters are validated in ``__post_init__``.  Invalid values
    raise ``ConfigurationError`` immediately rather than failing silently
    at inference time.

    Attributes
    ----------
    model_path : Path
        Absolute or relative path to the YOLO model weights file
        (e.g. ``models/yolov8n.pt``).  The file does not need to exist
        at construction time — the ModelLoader validates existence at
        load time.  Defaults to ``settings.YOLO_MODEL_PATH``.
    confidence_threshold : float
        Minimum detection confidence in ``[0.0, 1.0]``.  Detections
        below this score are discarded.  Default ``0.5``.
    iou_threshold : float
        IoU threshold for non-maximum suppression in ``[0.0, 1.0]``.
        Default ``0.45``.
    imgsz : int
        Inference input size in pixels (square).  Must be a multiple of
        32.  Common values: 320, 640, 1280.  Default ``640``.
    device : str
        Target inference device: ``"cpu"``, ``"cuda"``, ``"mps"``, or
        ``"auto"`` (let the DeviceManager choose the best available).
        Default ``"auto"``.
    max_detections : int
        Maximum detections returned per image (>= 1).  Default ``300``.
    allowed_classes : Optional[List[Union[int, str]]]
        Class IDs (int) or class names (str) to keep.  ``None`` or an
        empty list means all classes are accepted.  Default ``None``.
    half_precision : bool
        Use FP16 inference when the device supports it.  Silently
        ignored on CPU.  Default ``False``.
    allow_download : bool
        When ``True``, the Ultralytics framework may download pretrained
        weights automatically if the model file is absent.  Default
        ``False`` — weights must be supplied explicitly to avoid silent
        large-file downloads.
    annotate_output : bool
        When ``True``, the visualizer generates annotated images by
        default.  Default ``True``.
    verbose : bool
        When ``True``, the Ultralytics model logs inference details to
        stdout.  Default ``False``.
    """

    model_path: Path = field(default_factory=lambda: settings.YOLO_MODEL_PATH)
    confidence_threshold: float = field(
        default_factory=lambda: settings.YOLO_CONFIDENCE_THRESHOLD
    )
    iou_threshold: float = field(
        default_factory=lambda: settings.YOLO_IOU_THRESHOLD
    )
    imgsz: int = 640
    device: str = "auto"
    max_detections: int = 300
    allowed_classes: Optional[List[Union[int, str]]] = None
    half_precision: bool = False
    allow_download: bool = False
    annotate_output: bool = True
    verbose: bool = False

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        """Validate all fields and coerce types where appropriate."""
        # Coerce model_path to Path
        if not isinstance(self.model_path, Path):
            self.model_path = Path(self.model_path)

        # Confidence threshold
        if not isinstance(self.confidence_threshold, (int, float)):
            raise ConfigurationError(
                "confidence_threshold must be a float; "
                f"got {type(self.confidence_threshold).__name__}"
            )
        if not 0.0 <= float(self.confidence_threshold) <= 1.0:
            raise ConfigurationError(
                "confidence_threshold must be in [0.0, 1.0]; "
                f"got {self.confidence_threshold}"
            )
        self.confidence_threshold = float(self.confidence_threshold)

        # IoU threshold
        if not isinstance(self.iou_threshold, (int, float)):
            raise ConfigurationError(
                "iou_threshold must be a float; "
                f"got {type(self.iou_threshold).__name__}"
            )
        if not 0.0 <= float(self.iou_threshold) <= 1.0:
            raise ConfigurationError(
                "iou_threshold must be in [0.0, 1.0]; "
                f"got {self.iou_threshold}"
            )
        self.iou_threshold = float(self.iou_threshold)

        # Image size
        if not isinstance(self.imgsz, int) or self.imgsz <= 0:
            raise ConfigurationError(
                f"imgsz must be a positive integer; got {self.imgsz}"
            )
        if self.imgsz % 32 != 0:
            raise ConfigurationError(
                f"imgsz must be a multiple of 32; got {self.imgsz}"
            )

        # Device
        if self.device not in VALID_DEVICES:
            raise ConfigurationError(
                f"device must be one of {VALID_DEVICES}; got '{self.device}'"
            )

        # Max detections
        if not isinstance(self.max_detections, int) or self.max_detections < 1:
            raise ConfigurationError(
                f"max_detections must be an integer >= 1; got {self.max_detections}"
            )

        # Allowed classes — may be None, empty list, or a list of int/str
        if self.allowed_classes is not None:
            if not isinstance(self.allowed_classes, list):
                raise ConfigurationError(
                    "allowed_classes must be a list or None; "
                    f"got {type(self.allowed_classes).__name__}"
                )
            for item in self.allowed_classes:
                if not isinstance(item, (int, str)):
                    raise ConfigurationError(
                        "allowed_classes items must be int (class ID) or "
                        f"str (class name); got {type(item).__name__}: {item!r}"
                    )

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def has_class_filter(self) -> bool:
        """True when class filtering is active (non-empty allowed_classes)."""
        return bool(self.allowed_classes)

    @property
    def model_path_str(self) -> str:
        """Model path as a plain string (useful for framework calls)."""
        return str(self.model_path)

    def as_dict(self) -> dict:
        """Return a JSON-serialisable snapshot of this configuration."""
        return {
            "model_path": str(self.model_path),
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "imgsz": self.imgsz,
            "device": self.device,
            "max_detections": self.max_detections,
            "allowed_classes": self.allowed_classes,
            "half_precision": self.half_precision,
            "allow_download": self.allow_download,
            "annotate_output": self.annotate_output,
            "verbose": self.verbose,
        }

    def __repr__(self) -> str:
        return (
            f"YOLOConfig("
            f"model='{self.model_path.name}', "
            f"conf={self.confidence_threshold}, "
            f"iou={self.iou_threshold}, "
            f"imgsz={self.imgsz}, "
            f"device='{self.device}')"
        )
