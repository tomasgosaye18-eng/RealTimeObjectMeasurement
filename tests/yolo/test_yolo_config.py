"""
tests.yolo.test_yolo_config
----------------------------
Unit tests for YOLOConfig configuration dataclass.

Tests cover:
- Default initialization
- Custom parameter validation
- Confidence/IoU threshold validation
- Image size validation
- Device validation
- Allowed classes validation
"""

import pytest
from pathlib import Path

from src.yolo.yolo_config import YOLOConfig
from src.yolo.exceptions import ConfigurationError


class TestYOLOConfigDefaults:
    """Test default YOLOConfig initialization."""

    def test_default_initialization(self):
        """YOLOConfig should initialize with sensible defaults."""
        cfg = YOLOConfig()
        assert isinstance(cfg.model_path, Path)
        assert 0.0 <= cfg.confidence_threshold <= 1.0
        assert 0.0 <= cfg.iou_threshold <= 1.0
        assert cfg.imgsz > 0
        assert cfg.device in ("cpu", "cuda", "mps", "auto")
        assert cfg.max_detections >= 1

    def test_default_values(self):
        """Default values should match expected constants."""
        cfg = YOLOConfig()
        assert cfg.confidence_threshold == 0.5
        assert cfg.iou_threshold == 0.45
        assert cfg.imgsz == 640
        assert cfg.device == "auto"
        assert cfg.max_detections == 300
        assert cfg.half_precision is False
        assert cfg.allow_download is False


class TestYOLOConfigValidation:
    """Test parameter validation in __post_init__."""

    def test_valid_confidence_threshold(self):
        """Valid confidence thresholds should be accepted."""
        for conf in [0.0, 0.25, 0.5, 0.75, 1.0]:
            cfg = YOLOConfig(confidence_threshold=conf)
            assert cfg.confidence_threshold == conf

    def test_invalid_confidence_threshold_low(self):
        """Confidence threshold below 0.0 should raise."""
        with pytest.raises(ConfigurationError, match="confidence_threshold"):
            YOLOConfig(confidence_threshold=-0.1)

    def test_invalid_confidence_threshold_high(self):
        """Confidence threshold above 1.0 should raise."""
        with pytest.raises(ConfigurationError, match="confidence_threshold"):
            YOLOConfig(confidence_threshold=1.5)

    def test_valid_iou_threshold(self):
        """Valid IoU thresholds should be accepted."""
        for iou in [0.0, 0.3, 0.45, 0.7, 1.0]:
            cfg = YOLOConfig(iou_threshold=iou)
            assert cfg.iou_threshold == iou

    def test_invalid_iou_threshold_low(self):
        """IoU threshold below 0.0 should raise."""
        with pytest.raises(ConfigurationError, match="iou_threshold"):
            YOLOConfig(iou_threshold=-0.5)

    def test_invalid_iou_threshold_high(self):
        """IoU threshold above 1.0 should raise."""
        with pytest.raises(ConfigurationError, match="iou_threshold"):
            YOLOConfig(iou_threshold=2.0)

    def test_valid_imgsz(self):
        """Valid image sizes (multiples of 32) should be accepted."""
        for size in [320, 416, 512, 640, 1280]:
            cfg = YOLOConfig(imgsz=size)
            assert cfg.imgsz == size

    def test_invalid_imgsz_not_multiple_of_32(self):
        """Image size not a multiple of 32 should raise."""
        with pytest.raises(ConfigurationError, match="must be a multiple of 32"):
            YOLOConfig(imgsz=600)

    def test_invalid_imgsz_negative(self):
        """Negative image size should raise."""
        with pytest.raises(ConfigurationError, match="positive integer"):
            YOLOConfig(imgsz=-640)

    def test_valid_device(self):
        """Valid device strings should be accepted."""
        for device in ["cpu", "cuda", "mps", "auto"]:
            cfg = YOLOConfig(device=device)
            assert cfg.device == device

    def test_invalid_device(self):
        """Invalid device string should raise."""
        with pytest.raises(ConfigurationError, match="device must be one of"):
            YOLOConfig(device="tpu")

    def test_valid_max_detections(self):
        """Valid max_detections should be accepted."""
        for max_det in [1, 10, 100, 500]:
            cfg = YOLOConfig(max_detections=max_det)
            assert cfg.max_detections == max_det

    def test_invalid_max_detections_zero(self):
        """max_detections=0 should raise."""
        with pytest.raises(ConfigurationError, match="max_detections"):
            YOLOConfig(max_detections=0)

    def test_invalid_max_detections_negative(self):
        """Negative max_detections should raise."""
        with pytest.raises(ConfigurationError, match="max_detections"):
            YOLOConfig(max_detections=-1)


class TestYOLOConfigClassFilter:
    """Test allowed_classes validation and filtering."""

    def test_allowed_classes_none(self):
        """allowed_classes=None should be accepted (no filter)."""
        cfg = YOLOConfig(allowed_classes=None)
        assert cfg.allowed_classes is None
        assert cfg.has_class_filter is False

    def test_allowed_classes_empty_list(self):
        """Empty allowed_classes list should be accepted (no filter)."""
        cfg = YOLOConfig(allowed_classes=[])
        assert cfg.allowed_classes == []
        assert cfg.has_class_filter is False

    def test_allowed_classes_integers(self):
        """Integer class IDs should be accepted."""
        cfg = YOLOConfig(allowed_classes=[0, 1, 2])
        assert cfg.allowed_classes == [0, 1, 2]
        assert cfg.has_class_filter is True

    def test_allowed_classes_strings(self):
        """String class names should be accepted."""
        cfg = YOLOConfig(allowed_classes=["person", "car", "dog"])
        assert cfg.allowed_classes == ["person", "car", "dog"]
        assert cfg.has_class_filter is True

    def test_allowed_classes_mixed(self):
        """Mixed int and str should be accepted."""
        cfg = YOLOConfig(allowed_classes=[0, "car", 2, "dog"])
        assert 0 in cfg.allowed_classes
        assert "car" in cfg.allowed_classes

    def test_invalid_allowed_classes_not_list(self):
        """Non-list allowed_classes should raise."""
        with pytest.raises(ConfigurationError, match="must be a list or None"):
            YOLOConfig(allowed_classes="person")

    def test_invalid_allowed_classes_item_type(self):
        """Invalid item types in allowed_classes should raise."""
        with pytest.raises(ConfigurationError, match="must be int.*or str"):
            YOLOConfig(allowed_classes=[0, 3.14, "car"])


class TestYOLOConfigProperties:
    """Test configuration properties and helpers."""

    def test_has_class_filter_true(self):
        """has_class_filter should be True when classes are specified."""
        cfg = YOLOConfig(allowed_classes=["person"])
        assert cfg.has_class_filter is True

    def test_has_class_filter_false_none(self):
        """has_class_filter should be False when None."""
        cfg = YOLOConfig(allowed_classes=None)
        assert cfg.has_class_filter is False

    def test_has_class_filter_false_empty(self):
        """has_class_filter should be False when empty list."""
        cfg = YOLOConfig(allowed_classes=[])
        assert cfg.has_class_filter is False

    def test_model_path_str(self):
        """model_path_str should return string representation."""
        cfg = YOLOConfig(model_path=Path("models/yolov8n.pt"))
        assert cfg.model_path_str == str(Path("models/yolov8n.pt"))

    def test_as_dict(self):
        """as_dict() should return JSON-serializable dict."""
        cfg = YOLOConfig()
        d = cfg.as_dict()
        assert isinstance(d, dict)
        assert "model_path" in d
        assert "confidence_threshold" in d
        assert "device" in d
        assert isinstance(d["model_path"], str)

    def test_repr(self):
        """__repr__ should return readable string."""
        cfg = YOLOConfig()
        r = repr(cfg)
        assert "YOLOConfig" in r
        assert "conf=" in r or "confidence" in r


class TestYOLOConfigModelPath:
    """Test model_path handling."""

    def test_model_path_as_path(self):
        """Path object should be accepted."""
        path = Path("models/custom.pt")
        cfg = YOLOConfig(model_path=path)
        assert isinstance(cfg.model_path, Path)
        assert cfg.model_path == path

    def test_model_path_as_string(self):
        """String path should be converted to Path."""
        cfg = YOLOConfig(model_path="models/yolov8s.pt")
        assert isinstance(cfg.model_path, Path)
        assert cfg.model_path.name == "yolov8s.pt"
