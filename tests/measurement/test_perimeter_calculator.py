"""Tests for src.measurement.perimeter_calculator."""

import numpy as np
import pytest

from src.calibration.calibration_profile import CalibrationProfile
from src.detection.detection_result import BoundingBox, DetectedObject
from src.measurement.coordinate_measurement import CoordinateMeasurer
from src.measurement.exceptions import PerimeterCalculationError
from src.measurement.perimeter_calculator import PerimeterCalculator
from tests.measurement.conftest import rectangle_contour


class TestScalePerimeter:
    """Scale-based perimeter calculation."""

    def test_simple_rectangle_scale(
        self, simple_object: DetectedObject, scale_profile: CalibrationProfile
    ):
        """
        500×250 px rectangle, scale 50 px/cm.
        pixel_perimeter = 2*(500+250) = 1500 px
        Expected: 1500 / 50 = 30 cm.
        """
        coord = CoordinateMeasurer(scale_profile)
        calc = PerimeterCalculator(scale_profile, coord)
        perimeter = calc.calculate(simple_object)
        assert perimeter is not None
        assert perimeter == pytest.approx(30.0, abs=0.5)

    def test_known_perimeter(self, scale_profile: CalibrationProfile):
        """100×100 px square → perimeter = 400 px / 50 = 8 cm."""
        bbox = BoundingBox(x=0, y=0, width=100, height=100)
        contour = rectangle_contour(0, 0, 100, 100)
        import cv2
        perimeter_px = cv2.arcLength(contour.astype(np.float32), True)
        obj = DetectedObject(
            object_id=0, bbox=bbox, contour=contour,
            contour_area=10000.0, perimeter=perimeter_px,
            aspect_ratio=1.0, solidity=1.0,
        )
        coord = CoordinateMeasurer(scale_profile)
        calc = PerimeterCalculator(scale_profile, coord)
        perimeter = calc.calculate(obj)
        assert perimeter is not None
        assert perimeter == pytest.approx(8.0, abs=0.2)

    def test_empty_contour_raises(self, scale_profile: CalibrationProfile):
        bbox = BoundingBox(x=0, y=0, width=100, height=50)
        empty_contour = np.array([], dtype=np.int32)
        obj = DetectedObject(
            object_id=0, bbox=bbox, contour=empty_contour,
            contour_area=0.0, perimeter=0.0,
            aspect_ratio=2.0, solidity=1.0,
        )
        coord = CoordinateMeasurer(scale_profile)
        calc = PerimeterCalculator(scale_profile, coord)
        with pytest.raises(PerimeterCalculationError):
            calc.calculate(obj)


class TestPerspectivePerimeter:
    """Perspective-corrected perimeter calculation."""

    def test_perspective_perimeter(
        self, perspective_profile: CalibrationProfile
    ):
        """
        20×20 px square at origin, mapped via 100 px → 10 cm.
        Expected: 2×2 cm square → perimeter = 8 cm.
        """
        bbox = BoundingBox(x=0, y=0, width=20, height=20)
        contour = rectangle_contour(0, 0, 20, 20)
        obj = DetectedObject(
            object_id=0, bbox=bbox, contour=contour,
            contour_area=400.0, perimeter=80.0,
            aspect_ratio=1.0, solidity=1.0,
        )
        coord = CoordinateMeasurer(perspective_profile)
        calc = PerimeterCalculator(perspective_profile, coord)
        perimeter = calc.calculate(obj)
        assert perimeter is not None
        assert perimeter == pytest.approx(8.0, abs=0.5)

    def test_single_point_zero_perimeter(
        self, perspective_profile: CalibrationProfile
    ):
        """One point → perimeter = 0."""
        bbox = BoundingBox(x=10, y=10, width=1, height=1)
        contour = np.array([[[10, 10]]], dtype=np.int32)
        obj = DetectedObject(
            object_id=0, bbox=bbox, contour=contour,
            contour_area=0.0, perimeter=0.0,
            aspect_ratio=1.0, solidity=0.0,
        )
        coord = CoordinateMeasurer(perspective_profile)
        calc = PerimeterCalculator(perspective_profile, coord)
        perimeter = calc.calculate(obj)
        assert perimeter == 0.0

    def test_two_points_line_segment(
        self, perspective_profile: CalibrationProfile
    ):
        """
        Two points form a line segment:
        perimeter = 2×length (there and back).
        """
        bbox = BoundingBox(x=0, y=0, width=10, height=1)
        contour = np.array([[[0, 0]], [[10, 0]]], dtype=np.int32)
        obj = DetectedObject(
            object_id=0, bbox=bbox, contour=contour,
            contour_area=0.0, perimeter=20.0,
            aspect_ratio=10.0, solidity=0.0,
        )
        coord = CoordinateMeasurer(perspective_profile)
        calc = PerimeterCalculator(perspective_profile, coord)
        perimeter = calc.calculate(obj)
        # 10 px in test homography → 1 cm, so 2×1 = 2 cm.
        assert perimeter is not None
        assert perimeter == pytest.approx(2.0, abs=0.2)
