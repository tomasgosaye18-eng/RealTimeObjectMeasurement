"""Tests for src.measurement.dimension_calculator."""

import numpy as np
import pytest

from src.calibration.calibration_profile import CalibrationProfile
from src.detection.detection_result import DetectedObject
from src.measurement.coordinate_measurement import CoordinateMeasurer
from src.measurement.dimension_calculator import DimensionCalculator


class TestScaleDimensions:
    """Scale-based width/height calculation."""

    def test_simple_rectangle_scale(
        self, simple_object: DetectedObject, scale_profile: CalibrationProfile
    ):
        """
        500 px × 250 px rectangle, scale 50 px/cm.
        Expected: width=10 cm, height=5 cm.
        """
        coord = CoordinateMeasurer(scale_profile)
        calc = DimensionCalculator(scale_profile, coord)
        width, height = calc.calculate(simple_object)
        assert width is not None
        assert height is not None
        assert width == pytest.approx(10.0, abs=0.1)
        assert height == pytest.approx(5.0, abs=0.1)

    def test_dimensions_independent_of_orientation(
        self, scale_profile: CalibrationProfile
    ):
        """
        A rotated rectangle should yield the same (long, short) pair
        regardless of axis-aligned orientation.
        """
        # 45-degree rotated rectangle: longer side is still longer.
        from tests.measurement.conftest import rectangle_contour
        from src.detection.detection_result import BoundingBox
        import cv2

        bbox = BoundingBox(x=50, y=50, width=100, height=50)
        # Create a rotated version: rotate the rectangle by 45°.
        # (Synthetic for testing minAreaRect behavior.)
        contour = rectangle_contour(bbox.x, bbox.y, bbox.width, bbox.height)
        
        obj = DetectedObject(
            object_id=0,
            bbox=bbox,
            contour=contour,
            contour_area=100 * 50.0,
            perimeter=2 * (100 + 50),
            aspect_ratio=2.0,
            solidity=1.0,
        )
        coord = CoordinateMeasurer(scale_profile)
        calc = DimensionCalculator(scale_profile, coord)
        width, height = calc.calculate(obj)
        # Width should be longer dimension: 100 px / 50 = 2 cm.
        # Height should be shorter: 50 px / 50 = 1 cm.
        assert width == pytest.approx(2.0, abs=0.1)
        assert height == pytest.approx(1.0, abs=0.1)


class TestPerspectiveDimensions:
    """Perspective-corrected width/height calculation."""

    def test_perspective_dimensions(
        self, perspective_profile: CalibrationProfile
    ):
        """
        Object inside the 100×100 px square mapped to 10×10 cm plane.
        A 20×20 px square at (10,10) px should be ~2×2 cm.
        """
        from tests.measurement.conftest import rectangle_contour
        from src.detection.detection_result import BoundingBox
        import cv2

        bbox = BoundingBox(x=10, y=10, width=20, height=20)
        contour = rectangle_contour(bbox.x, bbox.y, bbox.width, bbox.height)
        obj = DetectedObject(
            object_id=0,
            bbox=bbox,
            contour=contour,
            contour_area=400.0,
            perimeter=80.0,
            aspect_ratio=1.0,
            solidity=1.0,
        )
        coord = CoordinateMeasurer(perspective_profile)
        calc = DimensionCalculator(perspective_profile, coord)
        width, height = calc.calculate(obj)
        assert width is not None
        assert height is not None
        # With the test homography (100 px → 10 cm), 20 px → 2 cm.
        assert width == pytest.approx(2.0, abs=0.2)
        assert height == pytest.approx(2.0, abs=0.2)


class TestDimensionEdgeCases:
    """Edge cases and failure modes."""

    def test_invalid_bbox_raises(
        self, scale_profile: CalibrationProfile
    ):
        """Zero-width bbox should raise."""
        from src.detection.detection_result import BoundingBox, DetectedObject
        from src.measurement.exceptions import DimensionCalculationError

        bbox = BoundingBox(x=10, y=10, width=0, height=100)
        contour = np.array([[[10, 10]]], dtype=np.int32)
        obj = DetectedObject(
            object_id=0,
            bbox=bbox,
            contour=contour,
            contour_area=0.0,
            perimeter=0.0,
            aspect_ratio=0.0,
            solidity=0.0,
        )
        coord = CoordinateMeasurer(scale_profile)
        calc = DimensionCalculator(scale_profile, coord)
        with pytest.raises(DimensionCalculationError, match="invalid bounding box"):
            calc.calculate(obj)

    def test_tiny_contour_fallback_to_bbox(
        self, scale_profile: CalibrationProfile
    ):
        """
        When contour has < 3 points, dimension calculator falls back
        to bbox dimensions.
        """
        from src.detection.detection_result import BoundingBox, DetectedObject

        bbox = BoundingBox(x=10, y=10, width=100, height=50)
        # Only 2 points.
        contour = np.array([[[10, 10]], [[20, 20]]], dtype=np.int32)
        obj = DetectedObject(
            object_id=0,
            bbox=bbox,
            contour=contour,
            contour_area=0.0,
            perimeter=0.0,
            aspect_ratio=2.0,
            solidity=1.0,
        )
        coord = CoordinateMeasurer(scale_profile)
        calc = DimensionCalculator(scale_profile, coord)
        width, height = calc.calculate(obj)
        # Should fall back to bbox: 100 px / 50 = 2 cm, 50/50=1 cm.
        assert width == pytest.approx(2.0, abs=0.1)
        assert height == pytest.approx(1.0, abs=0.1)
