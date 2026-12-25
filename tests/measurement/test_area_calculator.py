"""Tests for src.measurement.area_calculator."""

import numpy as np
import pytest

from src.calibration.calibration_profile import CalibrationProfile
from src.detection.detection_result import BoundingBox, DetectedObject
from src.measurement.area_calculator import AreaCalculator
from src.measurement.coordinate_measurement import CoordinateMeasurer
from src.measurement.exceptions import AreaCalculationError
from tests.measurement.conftest import rectangle_contour


class TestScaleArea:
    """Scale-based area calculation."""

    def test_simple_rectangle_scale(
        self, simple_object: DetectedObject, scale_profile: CalibrationProfile
    ):
        """
        500×250 px rectangle, scale 50 px/cm.
        pixel_area = 125 000 px²
        Expected area = 125 000 / 50² = 50 cm²
        """
        coord = CoordinateMeasurer(scale_profile)
        calc = AreaCalculator(scale_profile, coord)
        area = calc.calculate(simple_object)
        assert area is not None
        assert area == pytest.approx(50.0, abs=0.5)

    def test_known_area_different_scale(self, scale_profile: CalibrationProfile):
        """Scale 10 px/cm: a 100×50 px rectangle → 50 cm²."""
        from src.calibration.calibration_profile import CalibrationStatus
        from src.calibration.calibration_validator import ValidationResult
        profile = CalibrationProfile(
            profile_id="x",
            unit="cm",
            pixels_per_unit=10.0,
            validation=ValidationResult(),
            status=CalibrationStatus.ACTIVE,
        )
        bbox = BoundingBox(x=0, y=0, width=100, height=50)
        contour = rectangle_contour(0, 0, 100, 50)
        obj = DetectedObject(
            object_id=0, bbox=bbox, contour=contour,
            contour_area=5000.0, perimeter=300.0,
            aspect_ratio=2.0, solidity=1.0,
        )
        coord = CoordinateMeasurer(profile)
        calc = AreaCalculator(profile, coord)
        area = calc.calculate(obj)
        assert area == pytest.approx(50.0, abs=0.5)

    def test_empty_contour_raises(self, scale_profile: CalibrationProfile):
        bbox = BoundingBox(x=0, y=0, width=100, height=50)
        empty_contour = np.array([], dtype=np.int32)
        obj = DetectedObject(
            object_id=0, bbox=bbox, contour=empty_contour,
            contour_area=0.0, perimeter=0.0,
            aspect_ratio=2.0, solidity=1.0,
        )
        coord = CoordinateMeasurer(scale_profile)
        calc = AreaCalculator(scale_profile, coord)
        with pytest.raises(AreaCalculationError):
            calc.calculate(obj)

    def test_does_not_use_pixel_area_as_physical(
        self, simple_object: DetectedObject, scale_profile: CalibrationProfile
    ):
        """The returned area must not equal the raw pixel area."""
        coord = CoordinateMeasurer(scale_profile)
        calc = AreaCalculator(scale_profile, coord)
        area = calc.calculate(simple_object)
        # Pixel area ~125 000 — physical area should be much smaller.
        assert area is not None
        assert area < 1000.0, "Physical area must not equal pixel area."


class TestPerspectiveArea:
    """Perspective-corrected area calculation."""

    def test_perspective_area(
        self, perspective_profile: CalibrationProfile
    ):
        """
        30×30 px square at origin, mapped via 100 px → 10 cm homography.
        Expected: 3×3 cm → ~9 cm².
        """
        bbox = BoundingBox(x=0, y=0, width=30, height=30)
        contour = rectangle_contour(0, 0, 30, 30)
        obj = DetectedObject(
            object_id=0, bbox=bbox, contour=contour,
            contour_area=900.0, perimeter=120.0,
            aspect_ratio=1.0, solidity=1.0,
        )
        coord = CoordinateMeasurer(perspective_profile)
        calc = AreaCalculator(perspective_profile, coord)
        area = calc.calculate(obj)
        assert area is not None
        assert area == pytest.approx(9.0, abs=0.5)

    def test_degenerate_contour_returns_zero(
        self, perspective_profile: CalibrationProfile
    ):
        """Fewer than 3 points → polygon area = 0, no exception."""
        bbox = BoundingBox(x=0, y=0, width=20, height=20)
        contour = np.array([[[0, 0]], [[20, 0]]], dtype=np.int32)
        obj = DetectedObject(
            object_id=0, bbox=bbox, contour=contour,
            contour_area=0.0, perimeter=40.0,
            aspect_ratio=1.0, solidity=0.0,
        )
        coord = CoordinateMeasurer(perspective_profile)
        calc = AreaCalculator(perspective_profile, coord)
        area = calc.calculate(obj)
        assert area == 0.0
