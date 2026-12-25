"""
tests.calibration.test_calibration_validator
--------------------------------------------
Unit tests for src.calibration.calibration_validator.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration.calibration_config import CalibrationConfig
from src.calibration.calibration_validator import (
    ValidationResult,
    as_point_array,
    compute_reprojection_error,
    find_duplicates,
    is_collinear,
    validate_homography_matrix,
    validate_output_dimensions,
    validate_point_correspondences,
    validate_point_set,
    validate_reference_dimensions,
    validate_scale_value,
)
from src.calibration.exceptions import CalibrationValidationError


# ---------------------------------------------------------------------------
# ValidationResult
# ---------------------------------------------------------------------------

class TestValidationResult:
    def test_empty_result_is_valid(self):
        result = ValidationResult()
        assert result.is_valid is True

    def test_error_makes_invalid(self):
        result = ValidationResult()
        result.add_error("bad")
        assert result.is_valid is False

    def test_warning_keeps_valid(self):
        result = ValidationResult()
        result.add_warning("hmm")
        assert result.is_valid is True

    def test_as_dict_round_trip(self):
        result = ValidationResult(metrics={"a": 1.0})
        result.add_error("e1")
        result.add_warning("w1")
        data = result.as_dict()
        restored = ValidationResult.from_dict(data)
        assert restored.errors == ["e1"]
        assert restored.warnings == ["w1"]
        assert restored.metrics == {"a": 1.0}
        assert restored.is_valid is False


# ---------------------------------------------------------------------------
# as_point_array
# ---------------------------------------------------------------------------

class TestAsPointArray:
    def test_valid_list(self):
        arr = as_point_array([[1, 2], [3, 4]])
        assert arr.shape == (2, 2)
        assert arr.dtype == np.float64

    def test_single_point_promoted(self):
        arr = as_point_array((5, 6))
        assert arr.shape == (1, 2)

    def test_none_raises(self):
        with pytest.raises(CalibrationValidationError):
            as_point_array(None)

    def test_empty_raises(self):
        with pytest.raises(CalibrationValidationError):
            as_point_array(np.empty((0, 2)))

    def test_wrong_shape_raises(self):
        with pytest.raises(CalibrationValidationError):
            as_point_array(np.zeros((3, 3)))

    def test_non_finite_raises(self):
        with pytest.raises(CalibrationValidationError):
            as_point_array([[np.inf, 0.0]])


# ---------------------------------------------------------------------------
# Point-set validation
# ---------------------------------------------------------------------------

class TestValidatePointSet:
    def test_valid_square(self):
        pts = [[0, 0], [10, 0], [10, 10], [0, 10]]
        result = validate_point_set(pts, min_count=4)
        assert result.is_valid

    def test_insufficient_count(self):
        pts = [[0, 0], [10, 0], [10, 10]]
        result = validate_point_set(pts, min_count=4)
        assert not result.is_valid
        assert any("at least 4" in e for e in result.errors)

    def test_duplicate_points_detected(self):
        pts = [[0, 0], [0, 0], [10, 0], [0, 10]]
        result = validate_point_set(pts, min_count=4)
        assert not result.is_valid
        assert any("duplicate" in e for e in result.errors)

    def test_collinear_points_detected(self):
        pts = [[0, 5], [10, 5], [20, 5], [30, 5]]
        result = validate_point_set(pts, min_count=4)
        assert not result.is_valid
        assert any("collinear" in e for e in result.errors)

    def test_malformed_input(self):
        result = validate_point_set(None, min_count=4)
        assert not result.is_valid


class TestFindDuplicates:
    def test_no_duplicates(self):
        pts = np.array([[0, 0], [10, 0], [10, 10]])
        assert find_duplicates(pts, 1e-6) == []

    def test_one_duplicate(self):
        pts = np.array([[0, 0], [0, 0], [10, 10]])
        pairs = find_duplicates(pts, 1e-6)
        assert (0, 1) in pairs

    def test_near_duplicate(self):
        pts = np.array([[0.0, 0.0], [1e-9, 1e-9]])
        assert len(find_duplicates(pts, 1e-6)) == 1


class TestIsCollinear:
    def test_square_not_collinear(self):
        pts = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
        assert is_collinear(pts, 1e-8) is False

    def test_line_collinear(self):
        pts = np.array([[0, 0], [5, 5], [10, 10], [15, 15]], dtype=float)
        assert is_collinear(pts, 1e-8) is True

    def test_two_points_not_collinear(self):
        pts = np.array([[0, 0], [5, 5]], dtype=float)
        assert is_collinear(pts, 1e-8) is False


# ---------------------------------------------------------------------------
# Correspondence validation
# ---------------------------------------------------------------------------

class TestValidatePointCorrespondences:
    def test_valid_correspondences(self):
        src = [[100, 100], [300, 100], [300, 300], [100, 300]]
        dst = [[0, 0], [10, 0], [10, 10], [0, 10]]
        result = validate_point_correspondences(src, dst)
        assert result.is_valid
        assert result.metrics["correspondence_count"] == 4

    def test_count_mismatch(self):
        src = [[100, 100], [300, 100], [300, 300], [100, 300]]
        dst = [[0, 0], [10, 0], [10, 10]]
        result = validate_point_correspondences(src, dst)
        assert not result.is_valid
        assert any("same number" in e for e in result.errors)

    def test_too_few_correspondences(self):
        src = [[100, 100], [300, 100]]
        dst = [[0, 0], [10, 0]]
        result = validate_point_correspondences(src, dst)
        assert not result.is_valid
        assert any("At least 4" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Homography matrix validation
# ---------------------------------------------------------------------------

class TestValidateHomographyMatrix:
    def test_identity_valid(self):
        result = validate_homography_matrix(np.eye(3))
        assert result.is_valid

    def test_singular_invalid(self):
        result = validate_homography_matrix(np.zeros((3, 3)))
        assert not result.is_valid
        assert any("singular" in e for e in result.errors)

    def test_wrong_shape_invalid(self):
        result = validate_homography_matrix(np.eye(4))
        assert not result.is_valid

    def test_none_invalid(self):
        result = validate_homography_matrix(None)
        assert not result.is_valid

    def test_non_finite_invalid(self):
        H = np.eye(3)
        H[0, 0] = np.nan
        result = validate_homography_matrix(H)
        assert not result.is_valid

    def test_determinant_metric(self):
        result = validate_homography_matrix(2.0 * np.eye(3))
        assert result.metrics["determinant"] == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# Reprojection error
# ---------------------------------------------------------------------------

class TestReprojectionError:
    def test_identity_zero_error(self):
        pts = np.array([[10.0, 20.0], [30.0, 40.0]])
        error = compute_reprojection_error(np.eye(3), pts, pts)
        assert error == pytest.approx(0.0, abs=1e-12)

    def test_translation_error(self):
        H = np.array(
            [[1, 0, 5], [0, 1, 0], [0, 0, 1]], dtype=np.float64
        )
        src = np.array([[0.0, 0.0]])
        dst = np.array([[5.0, 0.0]])  # matches translation
        error = compute_reprojection_error(H, src, dst)
        assert error == pytest.approx(0.0, abs=1e-12)

    def test_translation_mismatch(self):
        H = np.array(
            [[1, 0, 5], [0, 1, 0], [0, 0, 1]], dtype=np.float64
        )
        src = np.array([[0.0, 0.0]])
        dst = np.array([[0.0, 0.0]])  # 5 units off
        error = compute_reprojection_error(H, src, dst)
        assert error == pytest.approx(5.0)

    def test_count_mismatch_raises(self):
        with pytest.raises(CalibrationValidationError):
            compute_reprojection_error(
                np.eye(3),
                np.zeros((2, 2)),
                np.zeros((3, 2)),
            )


# ---------------------------------------------------------------------------
# Scalar validations
# ---------------------------------------------------------------------------

class TestScalarValidations:
    def test_valid_reference_dimensions(self):
        result = validate_reference_dimensions(10.0, 500.0)
        assert result.is_valid

    def test_zero_known_length_invalid(self):
        result = validate_reference_dimensions(0.0, 500.0)
        assert not result.is_valid

    def test_zero_pixel_length_invalid(self):
        result = validate_reference_dimensions(10.0, 0.0)
        assert not result.is_valid

    def test_negative_scale_invalid(self):
        result = validate_scale_value(-1.0)
        assert not result.is_valid

    def test_zero_scale_invalid(self):
        result = validate_scale_value(0.0)
        assert not result.is_valid

    def test_valid_scale(self):
        result = validate_scale_value(50.0)
        assert result.is_valid

    def test_valid_output_dimensions(self):
        result = validate_output_dimensions(800, 600)
        assert result.is_valid

    def test_zero_width_invalid(self):
        result = validate_output_dimensions(0, 600)
        assert not result.is_valid

    def test_zero_height_invalid(self):
        result = validate_output_dimensions(800, 0)
        assert not result.is_valid

    def test_non_int_dimensions_invalid(self):
        result = validate_output_dimensions("800", 600)
        assert not result.is_valid
