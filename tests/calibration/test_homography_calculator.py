"""
tests.calibration.test_homography_calculator
----------------------------------------------
Unit tests for src.calibration.homography_calculator.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration.calibration_config import CalibrationConfig
from src.calibration.homography_calculator import HomographyCalculator
from src.calibration.exceptions import HomographyError


# ---------------------------------------------------------------------------
# Fixtures — known synthetic transformations
# ---------------------------------------------------------------------------

@pytest.fixture()
def calculator() -> HomographyCalculator:
    return HomographyCalculator()


@pytest.fixture()
def unit_square_src() -> np.ndarray:
    """Image points of a unit square (pixels)."""
    return np.array(
        [
            [100.0, 100.0],
            [300.0, 100.0],
            [300.0, 300.0],
            [100.0, 300.0],
        ],
        dtype=np.float64,
    )


@pytest.fixture()
def unit_square_dst() -> np.ndarray:
    """Real-world points of the same square (10 cm side, origin at corner)."""
    return np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Valid homography calculation
# ---------------------------------------------------------------------------

class TestValidHomography:
    def test_four_point_identity(self, calculator, unit_square_src):
        """Same points in src and dst → identity-like homography."""
        result = calculator.compute(unit_square_src, unit_square_src.copy())
        assert result.matrix.shape == (3, 3)
        # Transforming a src point must reproduce it.
        src_h = unit_square_src.reshape(-1, 1, 2)
        import cv2
        projected = cv2.perspectiveTransform(src_h, result.matrix).reshape(-1, 2)
        np.testing.assert_allclose(projected, unit_square_src, atol=1e-8)

    def test_four_point_square_mapping(self, calculator, unit_square_src, unit_square_dst):
        result = calculator.compute(unit_square_src, unit_square_dst)
        assert result.matrix.shape == (3, 3)
        # Reprojection error of an exact homography is near zero.
        assert result.reprojection_error < 1e-6

    def test_reprojection_error_is_small(self, calculator, unit_square_src, unit_square_dst):
        result = calculator.compute(unit_square_src, unit_square_dst)
        assert result.reprojection_error < 1e-6

    def test_point_count(self, calculator, unit_square_src, unit_square_dst):
        result = calculator.compute(unit_square_src, unit_square_dst)
        assert result.point_count == 4

    def test_least_squares_method(self, calculator, unit_square_src, unit_square_dst):
        result = calculator.compute(
            unit_square_src, unit_square_dst, use_ransac=False
        )
        assert result.method == "least_squares"
        assert result.inlier_count == 4

    def test_ransac_outlier_rejection(self, calculator, unit_square_src, unit_square_dst):
        """Add one outlier point; RANSAC should flag it and still recover
        the transform from the 4 exact ones."""
        src = np.vstack([unit_square_src, [[400.0, 500.0]]])
        dst = np.vstack([unit_square_dst, [[99.0, 99.0]]])  # wildly wrong
        result = calculator.compute(src, dst, use_ransac=True, ransac_reproj_threshold=1.0)
        assert result.inlier_count == 4
        assert result.reprojection_error < 1.0

    def test_invert(self, calculator, unit_square_src, unit_square_dst):
        result = calculator.compute(unit_square_src, unit_square_dst)
        inverse = HomographyCalculator.invert(result.matrix)
        # H @ H_inv ≈ identity (up to scale)
        identity = result.matrix @ inverse
        np.testing.assert_allclose(
            identity / identity[2, 2], np.eye(3), atol=1e-8
        )


# ---------------------------------------------------------------------------
# Invalid point configurations
# ---------------------------------------------------------------------------

class TestInvalidPointConfigurations:
    def test_insufficient_points(self, calculator, unit_square_src, unit_square_dst):
        """Three correspondences are insufficient."""
        with pytest.raises(HomographyError):
            calculator.compute(unit_square_src[:3], unit_square_dst[:3])

    def test_no_points(self, calculator):
        with pytest.raises(HomographyError):
            calculator.compute([], [])

    def test_duplicate_points(self, calculator):
        """All four source points identical — cannot determine a
        homography."""
        src = np.array(
            [[100.0, 100.0]] * 4, dtype=np.float64
        )
        dst = np.array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [0.0, 10.0],
            ],
            dtype=np.float64,
        )
        with pytest.raises(HomographyError, match="duplicate"):
            calculator.compute(src, dst)

    def test_duplicate_real_world_points(self, calculator, unit_square_src):
        """All destination points identical — degenerate configuration."""
        dst = np.array([[5.0, 5.0]] * 4, dtype=np.float64)
        with pytest.raises(HomographyError, match="duplicate"):
            calculator.compute(unit_square_src, dst)

    def test_collinear_points(self, calculator):
        """All source points on one line."""
        src = np.array(
            [
                [0.0, 100.0],
                [100.0, 100.0],
                [200.0, 100.0],
                [300.0, 100.0],
            ],
            dtype=np.float64,
        )
        dst = np.array(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [10.0, 10.0],
                [0.0, 10.0],
            ],
            dtype=np.float64,
        )
        with pytest.raises(HomographyError, match="collinear"):
            calculator.compute(src, dst)

    def test_mismatched_point_counts(self, calculator, unit_square_src, unit_square_dst):
        with pytest.raises(HomographyError, match="same number"):
            calculator.compute(unit_square_src, unit_square_dst[:3])

    def test_non_finite_points(self, calculator):
        src = np.array(
            [[0.0, 0.0], [np.nan, 0.0], [0.0, 10.0], [10.0, 10.0]]
        )
        dst = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        )
        with pytest.raises(HomographyError):
            calculator.compute(src, dst)

    def test_negative_ransac_threshold(self, calculator, unit_square_src, unit_square_dst):
        with pytest.raises(HomographyError, match="threshold"):
            calculator.compute(
                unit_square_src, unit_square_dst,
                use_ransac=True, ransac_reproj_threshold=-1.0,
            )


# ---------------------------------------------------------------------------
# HomographyResult model
# ---------------------------------------------------------------------------

class TestHomographyResult:
    def test_as_dict(self, calculator, unit_square_src, unit_square_dst):
        result = calculator.compute(unit_square_src, unit_square_dst)
        d = result.as_dict()
        assert "method" in d
        assert "reprojection_error" in d
        assert d["point_count"] == 4


# ---------------------------------------------------------------------------
# Invert error handling
# ---------------------------------------------------------------------------

class TestInvert:
    def test_invert_singular(self):
        singular = np.zeros((3, 3), dtype=np.float64)
        with pytest.raises(HomographyError):
            HomographyCalculator.invert(singular)

    def test_invert_wrong_shape(self):
        with pytest.raises(HomographyError):
            HomographyCalculator.invert(np.eye(2))

    def test_invert_none(self):
        with pytest.raises(HomographyError):
            HomographyCalculator.invert(None)
