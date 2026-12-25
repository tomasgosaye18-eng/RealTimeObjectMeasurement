"""
tests.calibration.test_calibration_profile
--------------------------------------------
Unit tests for src.calibration.calibration_profile.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.calibration.calibration_profile import (
    CalibrationMethod,
    CalibrationProfile,
    CalibrationStatus,
)
from src.calibration.calibration_validator import ValidationResult


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestConstruction:
    def test_default_method_is_scale(self):
        profile = CalibrationProfile()
        assert profile.method is CalibrationMethod.SCALE

    def test_profile_id_generated(self):
        profile = CalibrationProfile()
        assert profile.profile_id.startswith("cal_")

    def test_created_at_set(self):
        profile = CalibrationProfile()
        assert profile.created_at

    def test_string_method_coerced(self):
        profile = CalibrationProfile(method="perspective")
        assert profile.method is CalibrationMethod.PERSPECTIVE

    def test_string_status_coerced(self):
        profile = CalibrationProfile(status="valid")
        assert profile.status is CalibrationStatus.VALID


# ---------------------------------------------------------------------------
# is_usable
# ---------------------------------------------------------------------------

class TestIsUsable:
    def test_valid_scale_profile_usable(self):
        profile = CalibrationProfile(
            method=CalibrationMethod.SCALE,
            pixels_per_unit=50.0,
            status=CalibrationStatus.VALID,
        )
        assert profile.is_usable is True

    def test_scale_without_ppu_not_usable(self):
        profile = CalibrationProfile(
            method=CalibrationMethod.SCALE,
            status=CalibrationStatus.VALID,
        )
        assert profile.is_usable is False

    def test_scale_zero_ppu_not_usable(self):
        profile = CalibrationProfile(
            method=CalibrationMethod.SCALE,
            pixels_per_unit=0.0,
            status=CalibrationStatus.VALID,
        )
        assert profile.is_usable is False

    def test_perspective_with_homography_usable(self):
        profile = CalibrationProfile(
            method=CalibrationMethod.PERSPECTIVE,
            homography=np.eye(3),
            status=CalibrationStatus.VALID,
        )
        assert profile.is_usable is True

    def test_perspective_without_homography_not_usable(self):
        profile = CalibrationProfile(
            method=CalibrationMethod.PERSPECTIVE,
            status=CalibrationStatus.VALID,
        )
        assert profile.is_usable is False

    def test_invalid_status_not_usable(self):
        profile = CalibrationProfile(
            method=CalibrationMethod.SCALE,
            pixels_per_unit=50.0,
            status=CalibrationStatus.INVALID,
        )
        assert profile.is_usable is False

    def test_validation_errors_not_usable(self):
        validation = ValidationResult(errors=["bad"])
        profile = CalibrationProfile(
            method=CalibrationMethod.SCALE,
            pixels_per_unit=50.0,
            status=CalibrationStatus.VALID,
            validation=validation,
        )
        assert profile.is_usable is False


# ---------------------------------------------------------------------------
# Inverse homography auto-computation
# ---------------------------------------------------------------------------

class TestInverseAutoComputation:
    def test_inverse_computed_when_missing(self):
        H = 2.0 * np.eye(3)
        profile = CalibrationProfile(
            method=CalibrationMethod.PERSPECTIVE,
            homography=H,
        )
        assert profile.inverse_homography is not None
        np.testing.assert_allclose(
            profile.inverse_homography, 0.5 * np.eye(3), atol=1e-12
        )


# ---------------------------------------------------------------------------
# JSON serialization round trip — SCALE
# ---------------------------------------------------------------------------

class TestScaleJsonRoundTrip:
    def _make_scale_profile(self) -> CalibrationProfile:
        return CalibrationProfile(
            profile_id="cal_scale_test",
            name="test scale",
            method=CalibrationMethod.SCALE,
            unit="cm",
            reference_length=10.0,
            reference_pixel_length=500.0,
            pixels_per_unit=50.0,
            source_image_size=(640, 480),
            validation=ValidationResult(metrics={"reprojection_error": 0.0}),
            status=CalibrationStatus.VALID,
        )

    def test_to_json_is_valid_json(self):
        text = self._make_scale_profile().to_json()
        data = json.loads(text)
        assert data["method"] == "scale"
        assert data["pixels_per_unit"] == 50.0
        assert data["homography"] is None

    def test_round_trip_preserves_fields(self):
        profile = self._make_scale_profile()
        restored = CalibrationProfile.from_json(profile.to_json())
        assert restored.profile_id == "cal_scale_test"
        assert restored.method is CalibrationMethod.SCALE
        assert restored.pixels_per_unit == pytest.approx(50.0)
        assert restored.reference_length == pytest.approx(10.0)
        assert restored.reference_pixel_length == pytest.approx(500.0)
        assert restored.unit == "cm"
        assert restored.source_image_size == (640, 480)
        assert restored.status is CalibrationStatus.VALID
        assert restored.validation.is_valid

    def test_from_json_missing_key_raises(self):
        with pytest.raises(ValueError, match="missing required keys"):
            CalibrationProfile.from_json('{"profile_id": "x"}')


# ---------------------------------------------------------------------------
# JSON serialization round trip — PERSPECTIVE
# ---------------------------------------------------------------------------

class TestPerspectiveJsonRoundTrip:
    def _make_perspective_profile(self) -> CalibrationProfile:
        H = np.array(
            [
                [0.05, 0.0, -5.0],
                [0.0, 0.05, -5.0],
                [0.0, 0.0, 1.0],
            ]
        )
        return CalibrationProfile(
            profile_id="cal_persp_test",
            name="test perspective",
            method=CalibrationMethod.PERSPECTIVE,
            unit="cm",
            homography=H,
            plane_size=(800, 600),
            validation=ValidationResult(
                metrics={"reprojection_error": 0.001, "inlier_count": 4}
            ),
            status=CalibrationStatus.VALID,
        )

    def test_to_json_contains_matrices(self):
        text = self._make_perspective_profile().to_json()
        data = json.loads(text)
        assert data["homography"] is not None
        assert data["inverse_homography"] is not None

    def test_round_trip_preserves_homography(self):
        profile = self._make_perspective_profile()
        restored = CalibrationProfile.from_json(profile.to_json())
        assert restored.method is CalibrationMethod.PERSPECTIVE
        np.testing.assert_allclose(
            restored.homography, profile.homography, atol=1e-12
        )
        np.testing.assert_allclose(
            restored.inverse_homography, profile.inverse_homography, atol=1e-12
        )
        assert restored.plane_size == (800, 600)
        assert restored.validation.metrics["inlier_count"] == 4

    def test_is_perspective_flag(self):
        profile = self._make_perspective_profile()
        assert profile.is_perspective is True
        assert profile.is_scale is False

    def test_is_scale_flag(self):
        profile = CalibrationProfile(
            method=CalibrationMethod.SCALE, pixels_per_unit=10.0
        )
        assert profile.is_scale is True
        assert profile.is_perspective is False


# ---------------------------------------------------------------------------
# File persistence
# ---------------------------------------------------------------------------

class TestFilePersistence:
    def test_save_and_load_file(self, tmp_path):
        profile = CalibrationProfile(
            profile_id="cal_file_test",
            method=CalibrationMethod.SCALE,
            pixels_per_unit=25.0,
            unit="mm",
            status=CalibrationStatus.VALID,
        )
        path = tmp_path / "cal_file_test.json"
        profile.save(path)
        assert path.exists()

        restored = CalibrationProfile.load(path)
        assert restored.profile_id == "cal_file_test"
        assert restored.pixels_per_unit == pytest.approx(25.0)

    def test_summary_strings(self):
        scale = CalibrationProfile(
            method=CalibrationMethod.SCALE,
            pixels_per_unit=50.0,
            unit="cm",
            status=CalibrationStatus.VALID,
        )
        assert "px/cm" in scale.summary()
        persp = CalibrationProfile(
            method=CalibrationMethod.PERSPECTIVE,
            homography=np.eye(3),
            plane_size=(800, 600),
            status=CalibrationStatus.VALID,
        )
        assert "perspective" in persp.summary()
