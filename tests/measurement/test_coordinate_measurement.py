"""Tests for src.measurement.coordinate_measurement."""

import numpy as np
import pytest

from src.calibration.calibration_profile import CalibrationProfile
from src.detection.detection_result import BoundingBox
from src.measurement.coordinate_measurement import CoordinateMeasurer
from src.measurement.exceptions import CoordinateMeasurementError


class TestPixelCentre:
    """Pixel-space centre calculation."""

    def test_center_pixels(self, simple_bbox: BoundingBox):
        """500×250 bbox at (10,10) → centre (260, 135)."""
        cx, cy = CoordinateMeasurer.center_pixels(simple_bbox)
        assert cx == pytest.approx(260.0)
        assert cy == pytest.approx(135.0)

    def test_zero_origin_bbox(self):
        bbox = BoundingBox(x=0, y=0, width=100, height=50)
        cx, cy = CoordinateMeasurer.center_pixels(bbox)
        assert cx == pytest.approx(50.0)
        assert cy == pytest.approx(25.0)


class TestPlaneCentre:
    """Plane-space centre calculation."""

    def test_scale_plane_centre(
        self, simple_bbox: BoundingBox, scale_profile: CalibrationProfile
    ):
        """
        Scale profile: pixel centre / ppu = plane centre.
        (260, 135) px / 50 px/cm = (5.2, 2.7) cm.
        """
        measurer = CoordinateMeasurer(scale_profile)
        cx, cy = measurer.center_plane(simple_bbox)
        assert cx is not None
        assert cy is not None
        assert cx == pytest.approx(5.2, abs=0.1)
        assert cy == pytest.approx(2.7, abs=0.1)

    def test_perspective_plane_centre(
        self, perspective_profile: CalibrationProfile
    ):
        """
        Perspective: 100 px → 10 cm, so a bbox at (10,10) → (1,1) cm.
        """
        bbox = BoundingBox(x=10, y=10, width=20, height=20)
        measurer = CoordinateMeasurer(perspective_profile)
        cx, cy = measurer.center_plane(bbox)
        # Centre at (20, 20) px → (2, 2) cm.
        assert cx is not None
        assert cy is not None
        assert cx == pytest.approx(2.0, abs=0.2)
        assert cy == pytest.approx(2.0, abs=0.2)


class TestContourProjection:
    """Contour-to-plane projection."""

    def test_contour_to_plane_perspective(
        self, perspective_profile: CalibrationProfile
    ):
        """Project four corners of a 20×20 px square at origin."""
        contour = np.array([
            [[0, 0]],
            [[20, 0]],
            [[20, 20]],
            [[0, 20]],
        ], dtype=np.int32)
        measurer = CoordinateMeasurer(perspective_profile)
        plane_pts = measurer.contour_to_plane(contour)
        assert plane_pts is not None
        assert plane_pts.shape == (4, 2)
        # (0,0) px → (0,0) cm, (20,0) → (2,0), etc.
        assert plane_pts[0][0] == pytest.approx(0.0, abs=0.1)
        assert plane_pts[1][0] == pytest.approx(2.0, abs=0.1)
        assert plane_pts[2][1] == pytest.approx(2.0, abs=0.1)

    def test_contour_to_plane_requires_perspective(
        self, scale_profile: CalibrationProfile
    ):
        """Scale profile has no transformer → raises."""
        contour = np.array([[[0, 0]], [[10, 0]]], dtype=np.int32)
        measurer = CoordinateMeasurer(scale_profile)
        with pytest.raises(CoordinateMeasurementError):
            measurer.contour_to_plane(contour)


class TestBboxCornersProjection:
    """Bounding-box corner projection."""

    def test_bbox_corners_to_plane(
        self, perspective_profile: CalibrationProfile
    ):
        """Project four axis-aligned corners."""
        bbox = BoundingBox(x=0, y=0, width=20, height=20)
        measurer = CoordinateMeasurer(perspective_profile)
        corners = measurer.bbox_corners_to_plane(bbox)
        assert corners is not None
        assert corners.shape == (4, 2)
        # TL, TR, BR, BL.
        assert corners[0][0] == pytest.approx(0.0, abs=0.1)
        assert corners[1][0] == pytest.approx(2.0, abs=0.1)
        assert corners[2][1] == pytest.approx(2.0, abs=0.1)

    def test_bbox_corners_requires_perspective(
        self, scale_profile: CalibrationProfile, simple_bbox: BoundingBox
    ):
        """Scale profile has no transformer → returns None."""
        measurer = CoordinateMeasurer(scale_profile)
        corners = measurer.bbox_corners_to_plane(simple_bbox)
        assert corners is None
