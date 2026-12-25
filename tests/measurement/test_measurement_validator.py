"""Tests for src.measurement.measurement_validator."""

import numpy as np
import pytest

from src.calibration.calibration_profile import CalibrationProfile
from src.detection.detection_result import BoundingBox, DetectedObject
from src.measurement.exceptions import MeasurementValidationError
from src.measurement.measurement_validator import MeasurementValidator


class TestCalibrationValidation:
    """Calibration profile checks."""

    def test_valid_scale_profile(self, scale_profile: CalibrationProfile):
        validator = MeasurementValidator()
        result = validator.check_calibration(scale_profile)
        assert result.is_valid
        assert len(result.errors) == 0

    def test_valid_perspective_profile(self, perspective_profile: CalibrationProfile):
        validator = MeasurementValidator()
        result = validator.check_calibration(perspective_profile)
        assert result.is_valid

    def test_none_profile(self):
        validator = MeasurementValidator()
        result = validator.check_calibration(None)
        assert not result.is_valid
        assert any("No calibration profile" in e for e in result.errors)

    def test_invalid_status_profile(self, invalid_profile: CalibrationProfile):
        validator = MeasurementValidator()
        result = validator.check_calibration(invalid_profile)
        assert not result.is_valid
        assert any("INVALID" in e for e in result.errors)

    def test_zero_ppu_profile(self, zero_ppu_profile: CalibrationProfile):
        validator = MeasurementValidator()
        result = validator.check_calibration(zero_ppu_profile)
        assert not result.is_valid
        assert any("pixels_per_unit" in e for e in result.errors)


class TestBboxValidation:
    """Bounding-box checks."""

    def test_valid_bbox(self, simple_bbox: BoundingBox):
        validator = MeasurementValidator()
        result = validator.check_bbox(simple_bbox)
        assert result.is_valid

    def test_none_bbox(self):
        validator = MeasurementValidator()
        result = validator.check_bbox(None)
        assert not result.is_valid
        assert any("no bounding box" in e for e in result.errors)

    def test_zero_width(self):
        bbox = BoundingBox(x=10, y=10, width=0, height=100)
        validator = MeasurementValidator()
        result = validator.check_bbox(bbox)
        assert not result.is_valid
        assert any("width" in e for e in result.errors)

    def test_zero_height(self):
        bbox = BoundingBox(x=10, y=10, width=100, height=0)
        validator = MeasurementValidator()
        result = validator.check_bbox(bbox)
        assert not result.is_valid
        assert any("height" in e for e in result.errors)


class TestContourValidation:
    """Contour checks."""

    def test_valid_contour(self, simple_contour: np.ndarray):
        validator = MeasurementValidator()
        result = validator.check_contour(simple_contour)
        assert result.is_valid

    def test_none_contour(self):
        validator = MeasurementValidator()
        result = validator.check_contour(None)
        assert not result.is_valid
        assert any("no contour" in e for e in result.errors)

    def test_empty_contour(self):
        validator = MeasurementValidator()
        result = validator.check_contour(np.array([]))
        assert not result.is_valid
        assert any("empty" in e for e in result.errors)

    def test_too_few_points_warning(self):
        # 2 points: not enough for a polygon.
        contour = np.array([[[10, 10]], [[20, 20]]], dtype=np.int32)
        validator = MeasurementValidator()
        result = validator.check_contour(contour)
        # Still valid structurally, but warning issued.
        assert result.is_valid
        assert len(result.warnings) > 0
        assert any("only 2" in w for w in result.warnings)


class TestObjectValidation:
    """Full DetectedObject checks."""

    def test_valid_object(self, simple_object: DetectedObject):
        validator = MeasurementValidator()
        result = validator.check_object(simple_object)
        assert result.is_valid

    def test_none_object(self):
        validator = MeasurementValidator()
        result = validator.check_object(None)
        assert not result.is_valid
        assert any("None" in e for e in result.errors)


class TestMeasurementValueValidation:
    """Post-calculation value checks."""

    def test_all_valid(self):
        validator = MeasurementValidator()
        result = validator.check_measurement_values(
            width=10.0, height=5.0, area=50.0, perimeter=30.0
        )
        assert result.is_valid

    def test_none_width(self):
        validator = MeasurementValidator()
        result = validator.check_measurement_values(
            width=None, height=5.0, area=50.0, perimeter=30.0
        )
        assert not result.is_valid
        assert any("Width" in e for e in result.errors)

    def test_negative_height(self):
        validator = MeasurementValidator()
        result = validator.check_measurement_values(
            width=10.0, height=-5.0, area=50.0, perimeter=30.0
        )
        assert not result.is_valid
        assert any("negative" in e.lower() for e in result.errors)

    def test_non_finite_area(self):
        validator = MeasurementValidator()
        result = validator.check_measurement_values(
            width=10.0, height=5.0, area=float("inf"), perimeter=30.0
        )
        assert not result.is_valid
        assert any("finite" in e.lower() for e in result.errors)

    def test_area_exceeds_bbox_bound(self):
        # Area cannot exceed width×height.
        validator = MeasurementValidator()
        result = validator.check_measurement_values(
            width=10.0, height=5.0, area=100.0, perimeter=30.0
        )
        assert not result.is_valid
        assert any("exceeds" in e for e in result.errors)


class TestStrictMode:
    """raise_if_invalid enforcement."""

    def test_raise_on_invalid(self):
        validator = MeasurementValidator()
        result = validator.check_dimension("Width", None)
        assert not result.is_valid
        with pytest.raises(MeasurementValidationError, match="Width"):
            validator.raise_if_invalid(result, context="Test")

    def test_no_raise_on_valid(self):
        validator = MeasurementValidator()
        result = validator.check_dimension("Width", 10.0)
        assert result.is_valid
        # Should not raise.
        validator.raise_if_invalid(result)
