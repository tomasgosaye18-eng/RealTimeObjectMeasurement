"""
tests.detection.test_object_properties
---------------------------------------
Unit tests for src.detection.object_properties.ObjectPropertyCalculator.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.detection.bounding_box import BoundingBoxCalculator
from src.detection.object_properties import ObjectPropertyCalculator
from src.detection.exceptions import ObjectPropertyError
from src.detection.detection_result import BoundingBox


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

def make_contour_from_blobs(blobs: list) -> list:
    """Extract external contours from a mask with filled rectangles."""
    mask = np.zeros((100, 200), dtype=np.uint8)
    for (r0, r1, c0, c1) in blobs:
        mask[r0:r1, c0:c1] = 255
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return contours


@pytest.fixture()
def calculator() -> ObjectPropertyCalculator:
    return ObjectPropertyCalculator()


@pytest.fixture()
def rectangle_contour() -> np.ndarray:
    """Contour of a filled 90x30 rectangle at (30, 20) — area 2700."""
    return make_contour_from_blobs([(20, 50, 30, 120)])[0]


# ---------------------------------------------------------------------------
# Rectangles — exact property values
# ---------------------------------------------------------------------------

class TestRectangleProperties:
    def test_contour_area_exact(self, calculator, rectangle_contour):
        obj = calculator.calculate(rectangle_contour, object_id=0)
        # cv2.contourArea of a filled rectangle contour counts interior
        # pixels: (w-1) * (h-1) = 89 * 29 = 2581
        assert obj.contour_area == pytest.approx(2581.0, abs=1.0)

    def test_bounding_box_dimensions(self, calculator, rectangle_contour):
        obj = calculator.calculate(rectangle_contour, object_id=0)
        assert obj.bbox_width == 90
        assert obj.bbox_height == 30
        assert obj.bbox_area == 2700

    def test_contour_area_differs_from_bbox_area(
        self, calculator, rectangle_contour
    ):
        """The two area notions must be clearly distinguished:
        contour area < bounding-box area for a filled rectangle."""
        obj = calculator.calculate(rectangle_contour, object_id=0)
        assert obj.contour_area < obj.bbox_area
        assert obj.extent == pytest.approx(
            obj.contour_area / obj.bbox_area, abs=1e-6
        )

    def test_perimeter_reasonable(self, calculator, rectangle_contour):
        obj = calculator.calculate(rectangle_contour, object_id=0)
        # Closed rectangle perimeter in pixels: 2*(89 + 29) = 236
        assert obj.perimeter == pytest.approx(236.0, abs=2.0)

    def test_center_coordinates(self, calculator, rectangle_contour):
        obj = calculator.calculate(rectangle_contour, object_id=0)
        assert obj.center_x == pytest.approx(75.0)
        assert obj.center_y == pytest.approx(35.0)

    def test_aspect_ratio(self, calculator, rectangle_contour):
        obj = calculator.calculate(rectangle_contour, object_id=0)
        assert obj.aspect_ratio == pytest.approx(3.0)

    def test_solidity_one_for_rectangle(
        self, calculator, rectangle_contour
    ):
        """A rectangle is convex, so solidity is 1.0."""
        obj = calculator.calculate(rectangle_contour, object_id=0)
        assert obj.solidity == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Non-convex shapes — solidity
# ---------------------------------------------------------------------------

class TestSolidity:
    def test_l_shape_solidity_below_one(self, calculator):
        # An L-shaped (non-convex) polygon: full block minus a corner
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 20:80] = 255
        mask[20:50, 50:80] = 0   # notch — creates an L
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        obj = calculator.calculate(contours[0], object_id=0)
        assert 0.0 < obj.solidity < 1.0

    def test_convex_shapes_solidity_one(self, calculator):
        contours = make_contour_from_blobs([(10, 60, 10, 60)])
        obj = calculator.calculate(contours[0], object_id=0)
        assert obj.solidity == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Degenerate contours
# ---------------------------------------------------------------------------

class TestDegenerateContours:
    def test_two_point_contour_handled_gracefully(self, calculator):
        """A 2-point contour encloses no area — it must not crash and
        must not raise any division-by-zero error."""
        pts = np.array([[[10, 10]], [[50, 50]]], dtype=np.int32)
        obj = calculator.calculate(pts, object_id=0)
        assert obj.contour_area == 0.0
        assert obj.solidity == 0.0
        assert np.isfinite(obj.aspect_ratio)

    def test_none_raises(self, calculator):
        with pytest.raises(ObjectPropertyError):
            calculator.calculate(None, object_id=0)

    def test_empty_raises(self, calculator):
        with pytest.raises(ObjectPropertyError):
            calculator.calculate(
                np.empty((0, 1, 2), dtype=np.int32), object_id=0
            )

    def test_flat_one_pixel_tall_contour_no_division_error(self, calculator):
        """A 1-pixel-tall blob must not cause a zero division in the
        aspect ratio or solidity calculations."""
        mask = np.zeros((50, 200), dtype=np.uint8)
        mask[25:26, 30:130] = 255
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        obj = calculator.calculate(contours[0], object_id=0)
        assert np.isfinite(obj.aspect_ratio)
        assert np.isfinite(obj.solidity)

    def test_single_pixel_contour_no_division_error(self, calculator):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[25, 25] = 255
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        obj = calculator.calculate(contours[0], object_id=0)
        assert np.isfinite(obj.aspect_ratio)
        assert obj.solidity == 0.0   # hull of a point has zero area


# ---------------------------------------------------------------------------
# Object IDs and dict output
# ---------------------------------------------------------------------------

class TestObjectIdentity:
    def test_object_id_stored(self, calculator, rectangle_contour):
        obj = calculator.calculate(rectangle_contour, object_id=7)
        assert obj.object_id == 7

    def test_precomputed_bbox_used(self, calculator, rectangle_contour):
        bbox = BoundingBoxCalculator().from_contour(rectangle_contour)
        obj = calculator.calculate(
            rectangle_contour, object_id=0, bbox=bbox
        )
        assert obj.bbox is bbox

    def test_as_dict_omits_contour(self, calculator, rectangle_contour):
        obj = calculator.calculate(rectangle_contour, object_id=0)
        d = obj.as_dict()
        assert "contour" not in d
        assert d["object_id"] == 0
        assert d["bbox_width"] == 90
        assert d["bbox_height"] == 30

    def test_properties_dict(self, calculator, rectangle_contour):
        d = calculator.calculate_properties_dict(rectangle_contour)
        assert set(d.keys()) == {
            "contour_area", "perimeter", "bbox", "aspect_ratio", "solidity"
        }

    def test_info_reports_processed_objects(self, calculator):
        assert calculator.get_info()["objects_processed"] == 0
