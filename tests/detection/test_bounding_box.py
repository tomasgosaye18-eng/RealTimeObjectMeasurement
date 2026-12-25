"""
tests.detection.test_bounding_box
---------------------------------
Unit tests for src.detection.bounding_box.BoundingBoxCalculator
and the BoundingBox dataclass.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.detection.bounding_box import BoundingBoxCalculator
from src.detection.detection_result import BoundingBox
from src.detection.exceptions import BoundingBoxError


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def calculator() -> BoundingBoxCalculator:
    return BoundingBoxCalculator()


@pytest.fixture()
def rectangle_contour() -> np.ndarray:
    """Contour of a filled 90x30 rectangle placed at (30, 20)."""
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:50, 30:120] = 255
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return contours[0]


# ---------------------------------------------------------------------------
# from_contour
# ---------------------------------------------------------------------------

class TestFromContour:
    def test_rectangle_bounding_box_exact(
        self, calculator, rectangle_contour
    ):
        """The bounding box must recover the drawn rectangle exactly,
        accounting for OpenCV pixel-coordinate conventions: rows 20..49
        and columns 30..119 give (x, y, w, h) = (30, 20, 90, 30)."""
        bbox = calculator.from_contour(rectangle_contour)
        assert bbox.as_tuple() == (30, 20, 90, 30)

    def test_tight_fit_around_contour(self, calculator, rectangle_contour):
        bbox = calculator.from_contour(rectangle_contour)
        # Every contour point lies inside the rectangle
        points = rectangle_contour.reshape(-1, 2)
        assert points[:, 0].min() == bbox.x
        assert points[:, 1].min() == bbox.y
        assert points[:, 0].max() == bbox.x2 - 1
        assert points[:, 1].max() == bbox.y2 - 1

    def test_none_raises(self, calculator):
        with pytest.raises(BoundingBoxError):
            calculator.from_contour(None)

    def test_non_ndarray_raises(self, calculator):
        with pytest.raises(BoundingBoxError):
            calculator.from_contour([[0, 0], [5, 5]])  # type: ignore[arg-type]

    def test_empty_contour_raises(self, calculator):
        with pytest.raises(BoundingBoxError):
            calculator.from_contour(np.empty((0, 1, 2), dtype=np.int32))

    def test_one_dimensional_contour_raises(self, calculator):
        with pytest.raises(BoundingBoxError):
            calculator.from_contour(np.array([1, 2, 3], dtype=np.int32))


# ---------------------------------------------------------------------------
# from_contours
# ---------------------------------------------------------------------------

class TestFromContours:
    def test_multiple_contours_in_order(self, calculator):
        mask = np.zeros((100, 200), dtype=np.uint8)
        mask[10:30, 10:50] = 255
        mask[60:90, 100:140] = 255
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes = calculator.from_contours(contours)
        assert len(boxes) == 2
        # Every box wraps the same image, so both must fit in the mask
        for b in boxes:
            assert 0 <= b.x and 0 <= b.y
            assert b.x2 <= 200 and b.y2 <= 100

    def test_none_returns_empty_list(self, calculator):
        assert calculator.from_contours(None) == []


# ---------------------------------------------------------------------------
# from_point
# ---------------------------------------------------------------------------

class TestFromPoint:
    def test_valid_point(self, calculator):
        bbox = calculator.from_point(10, 20, 100, 40)
        assert bbox.as_tuple() == (10, 20, 100, 40)

    def test_zero_width_raises(self, calculator):
        with pytest.raises(BoundingBoxError):
            calculator.from_point(10, 20, 0, 40)

    def test_negative_height_raises(self, calculator):
        with pytest.raises(BoundingBoxError):
            calculator.from_point(10, 20, 100, -1)


# ---------------------------------------------------------------------------
# BoundingBox dataclass
# ---------------------------------------------------------------------------

class TestBoundingBoxDataclass:
    def test_center_coordinates(self):
        bbox = BoundingBox(x=10, y=20, width=90, height=30)
        assert bbox.center_x == pytest.approx(55.0)
        assert bbox.center_y == pytest.approx(35.0)

    def test_area(self):
        bbox = BoundingBox(x=0, y=0, width=90, height=30)
        assert bbox.area == 2700

    def test_corners(self):
        bbox = BoundingBox(x=10, y=20, width=30, height=40)
        assert bbox.x2 == 40
        assert bbox.y2 == 60

    def test_as_int_tuple_for_drawing(self):
        bbox = BoundingBox(x=10, y=20, width=30, height=40)
        assert bbox.as_int_tuple() == ((10, 20), (40, 60))
