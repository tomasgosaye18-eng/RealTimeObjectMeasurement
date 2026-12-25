"""
tests.yolo.test_yolo_core
--------------------------
Core unit tests for Phase 8 YOLO module.

Consolidated test suite covering:
- YOLOResult and YOLODetection data structures
- DeviceManager
- YOLOVisualizer
- DetectionComparator
- YOLOMeasurementAdapter

Note: Tests that require a loaded YOLO model (YOLODetector, ModelLoader, etc.)
are marked with pytest.mark.skipif when ultralytics is not installed.
"""

import pytest
import numpy as np
from pathlib import Path

from src.yolo import (
    YOLODetection,
    YOLOResult,
    DeviceManager,
    YOLOVisualizer,
    DetectionComparator,
    YOLOMeasurementAdapter,
)
from src.yolo.exceptions import DeviceError
from src.detection.detection_result import DetectionResult, DetectedObject, BoundingBox
from src.calibration.calibration_profile import CalibrationProfile, CalibrationMethod
from src.measurement.measurement_result import MeasurementStatus


# =============================================================================
# YOLODetection Tests
# =============================================================================

class TestYOLODetection:
    """Test YOLODetection dataclass."""

    def test_creation(self):
        """YOLODetection should initialize with all required fields."""
        det = YOLODetection(
            object_id=0,
            class_id=0,
            class_name="person",
            confidence=0.95,
            x=100,
            y=200,
            width=50,
            height=80,
        )
        assert det.object_id == 0
        assert det.class_name == "person"
        assert det.confidence == 0.95

    def test_center_properties(self):
        """Center coordinates should be computed correctly."""
        det = YOLODetection(
            object_id=0, class_id=0, class_name="car", confidence=0.8,
            x=100, y=200, width=50, height=80,
        )
        assert det.center_x == 125.0
        assert det.center_y == 240.0

    def test_corner_properties(self):
        """Corner coordinates should be computed correctly."""
        det = YOLODetection(
            object_id=0, class_id=0, class_name="car", confidence=0.8,
            x=100, y=200, width=50, height=80,
        )
        assert det.x2 == 150
        assert det.y2 == 280

    def test_area_property(self):
        """Area should be computed as width * height."""
        det = YOLODetection(
            object_id=0, class_id=0, class_name="car", confidence=0.8,
            x=100, y=200, width=50, height=80,
        )
        assert det.area == 4000

    def test_aspect_ratio(self):
        """Aspect ratio should be width/height."""
        det = YOLODetection(
            object_id=0, class_id=0, class_name="car", confidence=0.8,
            x=100, y=200, width=100, height=50,
        )
        assert det.aspect_ratio == 2.0

    def test_as_tuple(self):
        """as_tuple() should return (x, y, width, height)."""
        det = YOLODetection(
            object_id=0, class_id=0, class_name="car", confidence=0.8,
            x=100, y=200, width=50, height=80,
        )
        assert det.as_tuple() == (100, 200, 50, 80)

    def test_as_xyxy(self):
        """as_xyxy() should return (x1, y1, x2, y2)."""
        det = YOLODetection(
            object_id=0, class_id=0, class_name="car", confidence=0.8,
            x=100, y=200, width=50, height=80,
        )
        assert det.as_xyxy() == (100, 200, 150, 280)

    def test_as_dict(self):
        """as_dict() should return JSON-serializable dict."""
        det = YOLODetection(
            object_id=0, class_id=0, class_name="car", confidence=0.8,
            x=100, y=200, width=50, height=80,
        )
        d = det.as_dict()
        assert isinstance(d, dict)
        assert d["object_id"] == 0
        assert d["class_name"] == "car"
        assert d["confidence"] == 0.8
        assert "center_x" in d
        assert "area" in d


# =============================================================================
# YOLOResult Tests
# =============================================================================

class TestYOLOResult:
    """Test YOLOResult dataclass."""

    def test_empty_result(self):
        """Empty YOLOResult should initialize correctly."""
        result = YOLOResult()
        assert result.detection_count == 0
        assert result.detections == []
        assert result.has_detections() is False

    def test_result_with_detections(self):
        """YOLOResult with detections should report correct count."""
        det1 = YOLODetection(0, 0, "person", 0.9, 10, 20, 30, 40)
        det2 = YOLODetection(1, 2, "car", 0.8, 50, 60, 70, 80)
        result = YOLOResult(
            detections=[det1, det2],
            detection_count=2,
            success=True,
            message="2 objects detected",
        )
        assert result.detection_count == 2
        assert result.has_detections() is True

    def test_get_detection(self):
        """get_detection() should return detection by ID."""
        det1 = YOLODetection(0, 0, "person", 0.9, 10, 20, 30, 40)
        det2 = YOLODetection(1, 2, "car", 0.8, 50, 60, 70, 80)
        result = YOLOResult(detections=[det1, det2], detection_count=2)
        
        found = result.get_detection(1)
        assert found is not None
        assert found.class_name == "car"
        
        not_found = result.get_detection(99)
        assert not_found is None

    def test_filter_by_class(self):
        """filter_by_class() should return matching detections."""
        det1 = YOLODetection(0, 0, "person", 0.9, 10, 20, 30, 40)
        det2 = YOLODetection(1, 0, "person", 0.85, 50, 60, 70, 80)
        det3 = YOLODetection(2, 2, "car", 0.8, 90, 100, 110, 120)
        result = YOLOResult(detections=[det1, det2, det3], detection_count=3)
        
        persons = result.filter_by_class("person")
        assert len(persons) == 2
        
        cars = result.filter_by_class("car")
        assert len(cars) == 1

    def test_filter_by_class_id(self):
        """filter_by_class_id() should return matching detections."""
        det1 = YOLODetection(0, 0, "person", 0.9, 10, 20, 30, 40)
        det2 = YOLODetection(1, 2, "car", 0.8, 50, 60, 70, 80)
        result = YOLOResult(detections=[det1, det2], detection_count=2)
        
        class_0 = result.filter_by_class_id(0)
        assert len(class_0) == 1
        assert class_0[0].class_name == "person"

    def test_get_class_names(self):
        """get_class_names() should return sorted unique names."""
        det1 = YOLODetection(0, 0, "person", 0.9, 10, 20, 30, 40)
        det2 = YOLODetection(1, 2, "car", 0.8, 50, 60, 70, 80)
        det3 = YOLODetection(2, 0, "person", 0.85, 90, 100, 110, 120)
        result = YOLOResult(detections=[det1, det2, det3], detection_count=3)
        
        names = result.get_class_names()
        assert names == ["car", "person"]  # sorted, unique

    def test_get_class_counts(self):
        """get_class_counts() should return dict of class → count."""
        det1 = YOLODetection(0, 0, "person", 0.9, 10, 20, 30, 40)
        det2 = YOLODetection(1, 2, "car", 0.8, 50, 60, 70, 80)
        det3 = YOLODetection(2, 0, "person", 0.85, 90, 100, 110, 120)
        result = YOLOResult(detections=[det1, det2, det3], detection_count=3)
        
        counts = result.get_class_counts()
        assert counts["person"] == 2
        assert counts["car"] == 1

    def test_as_dict(self):
        """as_dict() should return JSON-serializable dict."""
        det = YOLODetection(0, 0, "person", 0.9, 10, 20, 30, 40)
        result = YOLOResult(
            detections=[det],
            detection_count=1,
            model_name="yolov8n",
            inference_device="cpu",
            inference_time_ms=50.5,
            image_shape=(480, 640),
            success=True,
            message="1 object detected",
        )
        d = result.as_dict()
        assert isinstance(d, dict)
        assert d["detection_count"] == 1
        assert d["model_name"] == "yolov8n"
        assert "detections" in d
        assert "class_counts" in d

    def test_to_json(self):
        """to_json() should return valid JSON string."""
        result = YOLOResult(success=True, message="test")
        json_str = result.to_json()
        assert isinstance(json_str, str)
        assert "success" in json_str

    def test_from_dict(self):
        """from_dict() should reconstruct YOLOResult."""
        original = YOLOResult(
            detections=[YOLODetection(0, 0, "person", 0.9, 10, 20, 30, 40)],
            detection_count=1,
            success=True,
        )
        d = original.as_dict()
        reconstructed = YOLOResult.from_dict(d)
        assert reconstructed.detection_count == 1
        assert len(reconstructed.detections) == 1
        assert reconstructed.detections[0].class_name == "person"


# =============================================================================
# DeviceManager Tests
# =============================================================================

class TestDeviceManager:
    """Test DeviceManager for CPU/CUDA/MPS detection."""

    def test_initialization(self):
        """DeviceManager should initialize without errors."""
        dm = DeviceManager()
        assert dm is not None

    def test_cpu_always_available(self):
        """CPU device should always be available."""
        dm = DeviceManager()
        assert dm.is_device_available("cpu") is True

    def test_resolve_cpu(self):
        """Resolving 'cpu' should return 'cpu'."""
        dm = DeviceManager()
        device = dm.resolve_device("cpu")
        assert device == "cpu"

    def test_resolve_auto(self):
        """Resolving 'auto' should return a valid device."""
        dm = DeviceManager()
        device = dm.resolve_device("auto")
        assert device in ("cpu", "cuda", "mps")

    def test_get_device_info(self):
        """get_device_info() should return dict with availability flags."""
        dm = DeviceManager()
        info = dm.get_device_info()
        assert isinstance(info, dict)
        assert "cuda_available" in info
        assert "mps_available" in info
        assert "recommended_device" in info
        assert isinstance(info["cuda_available"], bool)

    def test_invalid_device(self):
        """Requesting invalid device should raise DeviceError."""
        dm = DeviceManager(allow_fallback=False)
        with pytest.raises(DeviceError, match="Unknown device"):
            dm.resolve_device("invalid")


# =============================================================================
# YOLOVisualizer Tests
# =============================================================================

class TestYOLOVisualizer:
    """Test YOLOVisualizer annotation functionality."""

    def test_initialization(self):
        """YOLOVisualizer should initialize with defaults."""
        vis = YOLOVisualizer()
        assert vis.show_bboxes is True
        assert vis.show_labels is True

    def test_draw_empty_result(self):
        """Drawing empty result should return copy of original image."""
        vis = YOLOVisualizer(show_overlay=False)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        result = YOLOResult()
        
        annotated = vis.draw(image, result)
        assert annotated.shape == image.shape
        assert annotated is not image  # should be a copy

    def test_draw_with_detections(self):
        """Drawing with detections should modify the image."""
        vis = YOLOVisualizer()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        det = YOLODetection(0, 0, "person", 0.9, 100, 100, 50, 80)
        result = YOLOResult(
            detections=[det],
            detection_count=1,
            model_name="yolov8n",
            inference_device="cpu",
            inference_time_ms=50.0,
            image_shape=(480, 640),
            success=True,
        )
        
        annotated = vis.draw(image, result)
        assert annotated.shape == image.shape
        # Annotated image should differ from blank
        assert not np.array_equal(annotated, image)

    def test_draw_single_detection(self):
        """draw_single() should annotate one detection."""
        vis = YOLOVisualizer(show_overlay=False)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        det = YOLODetection(0, 0, "car", 0.85, 200, 150, 60, 40)
        
        annotated = vis.draw_single(image, det)
        assert annotated.shape == image.shape
        assert annotated is not image

    def test_original_image_not_modified(self):
        """Original image should never be modified."""
        vis = YOLOVisualizer()
        image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        original_copy = image.copy()
        det = YOLODetection(0, 0, "test", 0.9, 10, 10, 20, 20)
        result = YOLOResult(detections=[det], detection_count=1, success=True)
        
        vis.draw(image, result)
        assert np.array_equal(image, original_copy)


# =============================================================================
# DetectionComparator Tests
# =============================================================================

class TestDetectionComparator:
    """Test DetectionComparator for YOLO vs contour comparison."""

    def test_initialization(self):
        """DetectionComparator should initialize with iou_threshold."""
        comp = DetectionComparator(iou_threshold=0.5)
        assert comp.iou_threshold == 0.5

    def test_compute_iou_no_overlap(self):
        """IoU should be 0.0 for non-overlapping boxes."""
        box1 = (0, 0, 10, 10)
        box2 = (20, 20, 10, 10)
        iou = DetectionComparator.compute_iou(box1, box2)
        assert iou == 0.0

    def test_compute_iou_full_overlap(self):
        """IoU should be 1.0 for identical boxes."""
        box1 = (10, 10, 20, 20)
        box2 = (10, 10, 20, 20)
        iou = DetectionComparator.compute_iou(box1, box2)
        assert iou == 1.0

    def test_compute_iou_partial_overlap(self):
        """IoU should be between 0 and 1 for partial overlap."""
        box1 = (0, 0, 20, 20)
        box2 = (10, 10, 20, 20)
        iou = DetectionComparator.compute_iou(box1, box2)
        assert 0.0 < iou < 1.0

    def test_compare_empty_results(self):
        """Comparing empty results should return zero counts."""
        comp = DetectionComparator()
        yolo_result = YOLOResult()
        contour_result = DetectionResult()
        
        summary = comp.compare(yolo_result, contour_result)
        assert summary["yolo_count"] == 0
        assert summary["contour_count"] == 0
        assert summary["count_difference"] == 0

    def test_compare_with_detections(self):
        """Comparing results with detections should return summary."""
        comp = DetectionComparator()
        yolo_det = YOLODetection(0, 0, "person", 0.9, 10, 10, 50, 80)
        yolo_result = YOLOResult(detections=[yolo_det], detection_count=1, inference_time_ms=25.0)
        
        bbox = BoundingBox(x=10, y=10, width=50, height=80)
        contour = np.array([[[10, 10]], [[60, 10]], [[60, 90]], [[10, 90]]], dtype=np.int32)
        contour_obj = DetectedObject(
            object_id=0, bbox=bbox, contour=contour,
            contour_area=4000.0, perimeter=260.0, aspect_ratio=0.625, solidity=1.0,
        )
        contour_result = DetectionResult(
            objects=[contour_obj],
            object_count=1,
            processing_time_ms=15.0,
        )
        
        summary = comp.compare(yolo_result, contour_result)
        assert summary["yolo_count"] == 1
        assert summary["contour_count"] == 1
        assert summary["count_difference"] == 0
        assert summary["yolo_time_ms"] == 25.0
        assert summary["contour_time_ms"] == 15.0


# =============================================================================
# YOLOMeasurementAdapter Tests
# =============================================================================

class TestYOLOMeasurementAdapter:
    """Test YOLOMeasurementAdapter for measurement integration."""

    def test_initialization(self):
        """YOLOMeasurementAdapter should initialize with defaults."""
        adapter = YOLOMeasurementAdapter()
        assert adapter.default_unit == "cm"
        assert adapter.precision == 2

    def test_measure_without_calibration(self):
        """Measuring without calibration should return CALIBRATION_REQUIRED."""
        adapter = YOLOMeasurementAdapter()
        det = YOLODetection(0, 0, "person", 0.9, 100, 100, 50, 80)
        yolo_result = YOLOResult(detections=[det], detection_count=1, success=True)
        
        measurements = adapter.measure(yolo_result, None)
        assert measurements.total_objects == 1
        assert measurements.successful_count == 0
        assert measurements.failed_count == 1
        assert measurements.measurements[0].status == MeasurementStatus.CALIBRATION_REQUIRED

    def test_measure_with_scale_calibration(self):
        """Measuring with scale calibration should compute width/height."""
        adapter = YOLOMeasurementAdapter()
        det = YOLODetection(0, 0, "person", 0.9, 100, 100, 100, 200)
        yolo_result = YOLOResult(detections=[det], detection_count=1, success=True)
        
        # Create a scale calibration profile (10 pixels per cm)
        profile = CalibrationProfile(
            name="test_scale",
            method=CalibrationMethod.SCALE,
            unit="cm",
            pixels_per_unit=10.0,
            reference_length=10.0,
            reference_pixel_length=100.0,
        )
        
        measurements = adapter.measure(yolo_result, profile)
        assert measurements.total_objects == 1
        m = measurements.measurements[0]
        assert m.status == MeasurementStatus.SUCCESS
        assert m.width == 10.0  # 100 pixels / 10 ppu
        assert m.height == 20.0  # 200 pixels / 10 ppu
        assert m.area is None  # Not computed from bbox alone
        assert m.perimeter is None

    def test_measurement_marked_as_approximate(self):
        """All measurements should include approximate warning."""
        adapter = YOLOMeasurementAdapter()
        det = YOLODetection(0, 0, "car", 0.8, 50, 50, 80, 60)
        yolo_result = YOLOResult(detections=[det], detection_count=1, success=True)
        
        profile = CalibrationProfile(
            name="test",
            method=CalibrationMethod.SCALE,
            unit="cm",
            pixels_per_unit=5.0,
            reference_length=10.0,
            reference_pixel_length=50.0,
        )
        
        measurements = adapter.measure(yolo_result, profile)
        m = measurements.measurements[0]
        assert len(m.validation_messages) > 0
        assert any("approximate" in msg.lower() or "bbox" in msg.lower() 
                   for msg in m.validation_messages)
