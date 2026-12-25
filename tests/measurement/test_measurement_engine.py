"""Tests for src.measurement.measurement_engine (Phase 7 integration)."""

import numpy as np
import pytest

from src.calibration.calibration_profile import (
    CalibrationMethod,
    CalibrationProfile,
    CalibrationStatus,
)
from src.calibration.calibration_validator import ValidationResult
from src.detection.detection_result import (
    BoundingBox,
    DetectedObject,
    DetectionResult,
    DetectionStatus,
)
from src.measurement.measurement_config import MeasurementConfig
from src.measurement.measurement_engine import MeasurementEngine
from src.measurement.measurement_result import MeasurementStatus
from tests.measurement.conftest import rectangle_contour


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_detection_result(objects: list) -> DetectionResult:
    return DetectionResult(
        objects=objects,
        object_count=len(objects),
        total_contours_found=len(objects),
        total_contours_accepted=len(objects),
        processing_time_ms=1.0,
        mask_shape=(480, 640),
        status=DetectionStatus(success=True, message="ok"),
    )


def _make_object(
    object_id: int,
    x: int, y: int, width: int, height: int,
) -> DetectedObject:
    import cv2
    bbox = BoundingBox(x=x, y=y, width=width, height=height)
    contour = rectangle_contour(x, y, width, height)
    area = float(cv2.contourArea(contour.astype(np.float32)))
    perim = float(cv2.arcLength(contour.astype(np.float32), True))
    return DetectedObject(
        object_id=object_id,
        bbox=bbox,
        contour=contour,
        contour_area=area,
        perimeter=perim,
        aspect_ratio=width / height,
        solidity=1.0,
    )


# ---------------------------------------------------------------------------
# No-calibration path
# ---------------------------------------------------------------------------

class TestNoCalibration:
    """When no (or invalid) calibration is provided."""

    def test_none_profile_returns_calibration_required(self, simple_object):
        engine = MeasurementEngine()
        dr = _make_detection_result([simple_object])
        result = engine.measure(dr, None)
        assert result.total_objects == 1
        assert result.successful_count == 0
        m = result.measurements[0]
        assert m.status == MeasurementStatus.CALIBRATION_REQUIRED
        assert m.width is None

    def test_invalid_profile_returns_calibration_required(
        self, simple_object, invalid_profile
    ):
        engine = MeasurementEngine()
        dr = _make_detection_result([simple_object])
        result = engine.measure(dr, invalid_profile)
        assert result.successful_count == 0

    def test_no_calibration_does_not_fabricate_measurements(
        self, simple_object
    ):
        """Must not return a zero as a measurement."""
        engine = MeasurementEngine()
        dr = _make_detection_result([simple_object])
        result = engine.measure(dr, None)
        m = result.measurements[0]
        assert m.width is None
        assert m.height is None
        assert m.area is None
        assert m.perimeter is None


# ---------------------------------------------------------------------------
# Scale measurement — canonical numerical test
# ---------------------------------------------------------------------------

class TestScaleMeasurement:
    """
    Canonical numerical verification:
    Rectangle 500×250 px, scale 50 px/cm.
    Expected: width=10, height=5, area=50, perimeter=30.
    """

    def test_canonical_rectangle(self, simple_object, scale_profile):
        engine = MeasurementEngine()
        dr = _make_detection_result([simple_object])
        result = engine.measure(dr, scale_profile)

        assert result.total_objects == 1
        assert result.successful_count == 1
        assert result.failed_count == 0
        assert result.calibration_profile_id == "test_scale"

        m = result.measurements[0]
        assert m.status in (MeasurementStatus.SUCCESS, MeasurementStatus.PARTIAL)
        assert m.width == pytest.approx(10.0, abs=0.2)
        assert m.height == pytest.approx(5.0, abs=0.2)
        assert m.area == pytest.approx(50.0, abs=1.0)
        assert m.perimeter == pytest.approx(30.0, abs=0.5)
        assert m.length_unit == "cm"
        assert m.area_unit == "cm2"
        assert m.measurement_method == "scale"

    def test_object_id_preserved(self, simple_object, scale_profile):
        simple_object.object_id = 7
        engine = MeasurementEngine()
        dr = _make_detection_result([simple_object])
        result = engine.measure(dr, scale_profile)
        assert result.measurements[0].object_id == 7

    def test_pixel_centre_preserved(self, simple_object, scale_profile):
        engine = MeasurementEngine()
        dr = _make_detection_result([simple_object])
        result = engine.measure(dr, scale_profile)
        m = result.measurements[0]
        assert m.center_x_px == pytest.approx(simple_object.center_x, abs=0.5)
        assert m.center_y_px == pytest.approx(simple_object.center_y, abs=0.5)


# ---------------------------------------------------------------------------
# Multiple objects
# ---------------------------------------------------------------------------

class TestMultipleObjects:
    """Engine handles a batch of objects."""

    def test_multiple_objects_measured(self, scale_profile):
        obj1 = _make_object(0, 0, 0, 100, 50)   # 100×50 px / 50 = 2×1 cm
        obj2 = _make_object(1, 200, 0, 50, 50)  # 50×50 px / 50 = 1×1 cm
        engine = MeasurementEngine()
        dr = _make_detection_result([obj1, obj2])
        result = engine.measure(dr, scale_profile)

        assert result.total_objects == 2
        assert result.successful_count == 2

        m0 = result.get_measurement(0)
        m1 = result.get_measurement(1)
        assert m0 is not None
        assert m1 is not None
        # Object 0: 100×50 px → 2×1 cm (minAreaRect on axis-aligned rect).
        assert m0.width == pytest.approx(2.0, abs=0.2)
        # Object 1: 50×50 px → 1×1 cm.
        assert m1.width == pytest.approx(1.0, abs=0.2)

    def test_individual_failure_does_not_crash_batch(self, scale_profile):
        """
        One bad object (zero-width bbox) is recorded as FAILED,
        the other is measured successfully.
        """
        good_obj = _make_object(0, 0, 0, 100, 50)

        # Build a bad object manually with zero-area contour but valid
        # enough to pass the detection step (we patch contour_area).
        bbox_bad = BoundingBox(x=10, y=10, width=100, height=100)
        # Give it a contour that will cause DimensionCalculationError:
        # a contour with a zero-width bbox is detected via bbox check.
        # We override bbox.width to 0 after construction.
        bad_contour = rectangle_contour(10, 10, 100, 100)
        bad_obj = DetectedObject(
            object_id=1,
            bbox=BoundingBox(x=10, y=10, width=0, height=100),  # bad!
            contour=bad_contour,
            contour_area=0.0, perimeter=0.0,
            aspect_ratio=0.0, solidity=0.0,
        )

        cfg = MeasurementConfig(include_failed_measurements=True)
        engine = MeasurementEngine(config=cfg)
        dr = _make_detection_result([good_obj, bad_obj])
        result = engine.measure(dr, scale_profile)

        assert result.total_objects == 2
        # Good object succeeded, bad one failed.
        assert result.successful_count >= 1
        m_bad = result.get_measurement(1)
        assert m_bad is not None
        assert m_bad.status == MeasurementStatus.FAILED


# ---------------------------------------------------------------------------
# Perspective measurement
# ---------------------------------------------------------------------------

class TestPerspectiveMeasurement:
    """Engine with perspective calibration."""

    def test_perspective_success(self, perspective_profile):
        """
        20×20 px square at origin, 100 px → 10 cm.
        Expected: width≈2 cm, height≈2 cm, area≈4 cm².
        """
        obj = _make_object(0, 0, 0, 20, 20)
        engine = MeasurementEngine()
        dr = _make_detection_result([obj])
        result = engine.measure(dr, perspective_profile)

        assert result.successful_count == 1
        m = result.measurements[0]
        assert m.measurement_method == "perspective"
        assert m.width == pytest.approx(2.0, abs=0.3)
        assert m.height == pytest.approx(2.0, abs=0.3)
        assert m.area == pytest.approx(4.0, abs=0.5)

    def test_perspective_plane_centre_populated(self, perspective_profile):
        """Plane centre coordinates must be populated for perspective."""
        obj = _make_object(0, 20, 20, 20, 20)
        engine = MeasurementEngine()
        dr = _make_detection_result([obj])
        result = engine.measure(dr, perspective_profile)
        m = result.measurements[0]
        assert m.center_x_plane is not None
        assert m.center_y_plane is not None


# ---------------------------------------------------------------------------
# Processing time
# ---------------------------------------------------------------------------

class TestProcessingTime:
    """Processing time is recorded and positive."""

    def test_processing_time_positive(self, simple_object, scale_profile):
        engine = MeasurementEngine()
        dr = _make_detection_result([simple_object])
        result = engine.measure(dr, scale_profile)
        assert result.processing_time_ms >= 0.0


# ---------------------------------------------------------------------------
# Exclude failed measurements
# ---------------------------------------------------------------------------

class TestExcludeFailedMeasurements:
    def test_exclude_failed_excludes_bad_objects(self, scale_profile):
        cfg = MeasurementConfig(include_failed_measurements=False)
        engine = MeasurementEngine(config=cfg)
        # Build bad object.
        bad_obj = DetectedObject(
            object_id=0,
            bbox=BoundingBox(x=10, y=10, width=0, height=10),  # invalid
            contour=rectangle_contour(10, 10, 0, 10),
            contour_area=0.0, perimeter=0.0,
            aspect_ratio=0.0, solidity=0.0,
        )
        dr = _make_detection_result([bad_obj])
        result = engine.measure(dr, scale_profile)
        assert len(result.measurements) == 0
