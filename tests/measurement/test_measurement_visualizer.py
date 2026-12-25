"""Tests for src.measurement.measurement_visualizer."""

import numpy as np
import pytest

from src.detection.detection_result import (
    BoundingBox,
    DetectedObject,
    DetectionResult,
    DetectionStatus,
)
from src.measurement.exceptions import MeasurementVisualizationError
from src.measurement.measurement_result import (
    MeasurementResult,
    MeasurementStatus,
    ObjectMeasurement,
)
from src.measurement.measurement_visualizer import MeasurementVisualizer
from tests.measurement.conftest import rectangle_contour


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _black_image(h: int = 480, w: int = 640) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _success_measurement(object_id: int) -> ObjectMeasurement:
    return ObjectMeasurement(
        object_id=object_id,
        width=10.0, height=5.0, area=50.0, perimeter=30.0,
        length_unit="cm", area_unit="cm2",
        center_x_px=320.0, center_y_px=240.0,
        measurement_method="scale",
        status=MeasurementStatus.SUCCESS,
    )


def _failed_measurement(object_id: int) -> ObjectMeasurement:
    return ObjectMeasurement(
        object_id=object_id,
        status=MeasurementStatus.CALIBRATION_REQUIRED,
        center_x_px=100.0, center_y_px=100.0,
        validation_messages=["No calibration."],
    )


def _detection_result_one_object(bbox: BoundingBox) -> DetectionResult:
    import cv2
    contour = rectangle_contour(bbox.x, bbox.y, bbox.width, bbox.height)
    obj = DetectedObject(
        object_id=0,
        bbox=bbox,
        contour=contour,
        contour_area=float(cv2.contourArea(contour.astype(np.float32))),
        perimeter=float(cv2.arcLength(contour.astype(np.float32), True)),
        aspect_ratio=bbox.width / bbox.height,
        solidity=1.0,
    )
    return DetectionResult(
        objects=[obj],
        object_count=1,
        total_contours_found=1,
        total_contours_accepted=1,
        processing_time_ms=1.0,
        mask_shape=(480, 640),
        status=DetectionStatus(success=True, message="ok"),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestDrawDoesNotModifyOriginal:
    """The visualizer must leave the source frame unchanged."""

    def test_original_image_unchanged(self):
        image = _black_image()
        original = image.copy()

        bbox = BoundingBox(x=50, y=50, width=100, height=50)
        dr = _detection_result_one_object(bbox)
        mr = MeasurementResult(
            measurements=[_success_measurement(0)],
            total_objects=1, successful_count=1, failed_count=0,
        )
        visualizer = MeasurementVisualizer()
        annotated = visualizer.draw(image, dr, mr)

        # Source image must be unchanged.
        np.testing.assert_array_equal(image, original)
        # Annotated image is a different object.
        assert annotated is not image

    def test_annotated_differs_from_original(self):
        image = _black_image()
        bbox = BoundingBox(x=50, y=50, width=100, height=50)
        dr = _detection_result_one_object(bbox)
        mr = MeasurementResult(
            measurements=[_success_measurement(0)],
            total_objects=1, successful_count=1, failed_count=0,
        )
        visualizer = MeasurementVisualizer()
        annotated = visualizer.draw(image, dr, mr)
        # The annotated image should differ (bounding box drawn).
        assert not np.array_equal(image, annotated), (
            "Annotated image should differ from blank original."
        )


class TestInvalidInput:
    """Visualizer rejects invalid images."""

    def test_none_image_raises(self):
        dr = DetectionResult(
            objects=[], object_count=0,
            total_contours_found=0, total_contours_accepted=0,
            processing_time_ms=0.0,
            status=DetectionStatus(success=True, message=""),
        )
        mr = MeasurementResult()
        visualizer = MeasurementVisualizer()
        with pytest.raises(MeasurementVisualizationError):
            visualizer.draw(None, dr, mr)

    def test_empty_array_raises(self):
        image = np.array([], dtype=np.uint8)
        dr = DetectionResult(
            objects=[], object_count=0,
            total_contours_found=0, total_contours_accepted=0,
            processing_time_ms=0.0,
            status=DetectionStatus(success=True, message=""),
        )
        mr = MeasurementResult()
        visualizer = MeasurementVisualizer()
        with pytest.raises(MeasurementVisualizationError):
            visualizer.draw(image, dr, mr)


class TestFailedMeasurementDisplay:
    """Failed objects are annotated distinctly."""

    def test_failed_object_draws_without_physical_values(self):
        """
        A failed measurement must not display width/height/area
        values — the label must only show status info.
        """
        image = _black_image()
        bbox = BoundingBox(x=50, y=50, width=100, height=50)
        dr = _detection_result_one_object(bbox)
        mr = MeasurementResult(
            measurements=[_failed_measurement(0)],
            total_objects=1, successful_count=0, failed_count=1,
        )
        visualizer = MeasurementVisualizer()
        annotated = visualizer.draw(image, dr, mr)
        # Must complete without error.
        assert annotated is not image
        assert annotated.shape == image.shape


class TestNoCalibrationDisplay:
    """When calibration is missing, no physical values are shown."""

    def test_calibration_required_status_in_label(self):
        visualizer = MeasurementVisualizer()
        m = _failed_measurement(0)
        lines = visualizer._build_label_lines(m)
        # Must include status info, not numeric measurements.
        combined = " ".join(lines)
        assert "calibration_required" in combined.lower()
        assert "W:" not in combined
        assert "H:" not in combined


class TestLabelContents:
    """Label lines contain the right fields."""

    def test_success_label_contains_dimensions(self):
        from src.measurement.measurement_config import MeasurementConfig
        cfg = MeasurementConfig(
            show_object_id=True, show_dimensions=True,
            show_area=True, show_perimeter=True, show_units=True,
        )
        visualizer = MeasurementVisualizer(config=cfg)
        m = _success_measurement(0)
        lines = visualizer._build_label_lines(m)
        combined = " ".join(lines)
        assert "W:" in combined
        assert "H:" in combined
        assert "A:" in combined
        assert "P:" in combined

    def test_toggled_off_dimensions(self):
        from src.measurement.measurement_config import MeasurementConfig
        cfg = MeasurementConfig(
            show_dimensions=False, show_area=False,
            show_perimeter=False, show_object_id=True,
        )
        visualizer = MeasurementVisualizer(config=cfg)
        m = _success_measurement(0)
        lines = visualizer._build_label_lines(m)
        combined = " ".join(lines)
        assert "W:" not in combined
        assert "H:" not in combined
        assert "A:" not in combined
