"""
tests.calibration.test_coordinate_transformer
-----------------------------------------------
Unit tests for src.calibration.coordinate_transformer.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration.coordinate_transformer import CoordinateTransformer
from src.calibration.exceptions import CoordinateTransformError


# ---------------------------------------------------------------------------
# Fixtures — a known image-to-plane homography
# ---------------------------------------------------------------------------

@pytest.fixture()
def known_homography() -> np.ndarray:
    """
    Maps the image square [100..300] x [100..300] (pixels) onto the
    real-world square [0..10] x [0..10] (cm):

        H = [[0.05, 0, -5],
             [0, 0.05, -5],
             [0, 0, 1]]

    so (100,100) → (0,0); (300,300) → (10,10).
    """
    return np.array(
        [
            [0.05, 0.0, -5.0],
            [0.0, 0.05, -5.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


@pytest.fixture()
def transformer(known_homography) -> CoordinateTransformer:
    return CoordinateTransformer(known_homography)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestConstruction:
    def test_rejects_invalid_matrix_shape(self):
        with pytest.raises(CoordinateTransformError):
            CoordinateTransformer(np.eye(2))

    def test_rejects_singular_matrix(self):
        with pytest.raises(CoordinateTransformError, match="singular|invert"):
            CoordinateTransformer(np.zeros((3, 3)))

    def test_rejects_none(self):
        with pytest.raises(CoordinateTransformError):
            CoordinateTransformer(None)


# ---------------------------------------------------------------------------
# Image → plane
# ---------------------------------------------------------------------------

class TestToPlane:
    def test_single_point(self, transformer):
        x, y = transformer.single_to_plane(100.0, 100.0)
        assert x == pytest.approx(0.0)
        assert y == pytest.approx(0.0)

    def test_opposite_corner(self, transformer):
        x, y = transformer.single_to_plane(300.0, 300.0)
        assert x == pytest.approx(10.0)
        assert y == pytest.approx(10.0)

    def test_center_point(self, transformer):
        x, y = transformer.single_to_plane(200.0, 200.0)
        assert x == pytest.approx(5.0)
        assert y == pytest.approx(5.0)

    def test_multiple_points(self, transformer):
        points = np.array(
            [
                [100.0, 100.0],
                [300.0, 100.0],
                [300.0, 300.0],
                [100.0, 300.0],
            ]
        )
        result = transformer.to_plane(points)
        expected = np.array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [0.0, 10.0],
            ]
        )
        np.testing.assert_allclose(result, expected, atol=1e-9)

    def test_output_shape(self, transformer):
        result = transformer.to_plane(np.array([[100.0, 100.0]]))
        assert result.shape == (1, 2)

    def test_list_of_lists_accepted(self, transformer):
        result = transformer.to_plane([[100.0, 100.0], [300.0, 300.0]])
        assert result.shape == (2, 2)


# ---------------------------------------------------------------------------
# Plane → image (inverse)
# ---------------------------------------------------------------------------

class TestToImage:
    def test_single_point(self, transformer):
        x, y = transformer.single_to_image(0.0, 0.0)
        assert x == pytest.approx(100.0)
        assert y == pytest.approx(100.0)

    def test_opposite_corner(self, transformer):
        x, y = transformer.single_to_image(10.0, 10.0)
        assert x == pytest.approx(300.0)
        assert y == pytest.approx(300.0)

    def test_multiple_points(self, transformer):
        points = np.array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [0.0, 10.0],
            ]
        )
        result = transformer.to_image(points)
        expected = np.array(
            [
                [100.0, 100.0],
                [300.0, 100.0],
                [300.0, 300.0],
                [100.0, 300.0],
            ]
        )
        np.testing.assert_allclose(result, expected, atol=1e-9)


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------

class TestRoundTrip:
    def test_round_trip_multiple_points(self, transformer):
        points = np.array(
            [
                [120.0, 150.0],
                [280.0, 110.0],
                [200.0, 250.0],
            ]
        )
        recovered = transformer.round_trip(points)
        np.testing.assert_allclose(recovered, points, atol=1e-9)

    def test_round_trip_single_point(self, transformer):
        x, y = 175.0, 260.0
        px, py = transformer.to_plane([x, y])[0]
        ix, iy = transformer.to_image([px, py])[0]
        assert ix == pytest.approx(x)
        assert iy == pytest.approx(y)


# ---------------------------------------------------------------------------
# Invalid inputs
# ---------------------------------------------------------------------------

class TestInvalidInputs:
    def test_none_points(self, transformer):
        with pytest.raises(CoordinateTransformError):
            transformer.to_plane(None)

    def test_malformed_points(self, transformer):
        with pytest.raises(CoordinateTransformError):
            transformer.to_plane(np.zeros((3, 5)))

    def test_non_finite_points(self, transformer):
        with pytest.raises(CoordinateTransformError):
            transformer.to_plane([[np.nan, 0.0]])


# ---------------------------------------------------------------------------
# Property-based consistency with a projective (non-affine) H
# ---------------------------------------------------------------------------

class TestProjectiveHomography:
    def test_projective_round_trip(self):
        """A genuinely projective matrix (non-affine last row)."""
        H = np.array(
            [
                [1.0, 0.001, 0.0],
                [0.0, 1.0, 0.0],
                [0.0001, 0.0002, 1.0],
            ],
            dtype=np.float64,
        )
        transformer = CoordinateTransformer(H)
        points = np.array(
            [[50.0, 50.0], [150.0, 80.0], [90.0, 200.0], [200.0, 200.0]]
        )
        recovered = transformer.round_trip(points)
        np.testing.assert_allclose(recovered, points, atol=1e-6)
