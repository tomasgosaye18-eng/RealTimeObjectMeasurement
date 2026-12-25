"""
tests.calibration.test_calibration_engine
--------------------------------------------
Integration-level tests for src.calibration.calibration_engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration.calibration_engine import CalibrationEngine
from src.calibration.calibration_profile import CalibrationStatus
from src.calibration.exceptions import (
    CalibrationError,
    CoordinateTransformError,
    HomographyError,
    InvalidScaleError,
    ProfileValidationError,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic planar correspondences
# ---------------------------------------------------------------------------

@pytest.fixture()
def engine(tmp_path) -> CalibrationEngine:
    return CalibrationEngine(profiles_dir=tmp_path / "profiles")


@pytest.fixture()
def square_correspondences():
    """
    Image square [100..300]² px ↔ real-world square [0..10]² cm.

    The exact homography is affine:
        [[0.05, 0, -5], [0, 0.05, -5], [0, 0, 1]]
    """
    image_points = np.array(
        [
            [100.0, 100.0],
            [300.0, 100.0],
            [300.0, 300.0],
            [100.0, 300.0],
        ]
    )
    real_world_points = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
        ]
    )
    return image_points, real_world_points


# ---------------------------------------------------------------------------
# Approach A — scale calibration
# ---------------------------------------------------------------------------

class TestCalibrateScale:
    def test_valid_scale_calibration(self, engine):
        profile = engine.calibrate_scale(
            known_length=10.0, pixel_length=500.0, unit="cm"
        )
        assert profile.pixels_per_unit == pytest.approx(50.0)
        assert profile.status is CalibrationStatus.VALID
        assert profile.validation.is_valid

    def test_zero_known_length_raises(self, engine):
        with pytest.raises(InvalidScaleError):
            engine.calibrate_scale(known_length=0.0, pixel_length=500.0)

    def test_zero_pixel_length_raises(self, engine):
        with pytest.raises(InvalidScaleError):
            engine.calibrate_scale(known_length=10.0, pixel_length=0.0)

    def test_profile_is_scale_method(self, engine):
        profile = engine.calibrate_scale(known_length=10.0, pixel_length=500.0)
        assert profile.is_scale is True


# ---------------------------------------------------------------------------
# Approach B — perspective calibration
# ---------------------------------------------------------------------------

class TestCalibratePerspective:
    def test_valid_perspective_calibration(self, engine, square_correspondences):
        img_pts, rw_pts = square_correspondences
        profile = engine.calibrate_perspective(
            image_points=img_pts, real_world_points=rw_pts
        )
        assert profile.status is CalibrationStatus.VALID
        assert profile.homography is not None
        assert profile.homography.shape == (3, 3)

    def test_insufficient_points_raises(self, engine):
        src = np.array([[0, 0], [10, 0], [10, 10]], dtype=np.float64)
        dst = np.array([[0, 0], [10, 0], [10, 10]], dtype=np.float64)
        with pytest.raises(HomographyError):
            engine.calibrate_perspective(src, dst)

    def test_collinear_points_raises(self, engine):
        src = np.array(
            [[0, 5], [10, 5], [20, 5], [30, 5]], dtype=np.float64
        )
        dst = np.array(
            [[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float64
        )
        with pytest.raises(HomographyError):
            engine.calibrate_perspective(src, dst)

    def test_profile_is_perspective_method(self, engine, square_correspondences):
        img_pts, rw_pts = square_correspondences
        profile = engine.calibrate_perspective(img_pts, rw_pts)
        assert profile.is_perspective is True


# ---------------------------------------------------------------------------
# Activation and persistence
# ---------------------------------------------------------------------------

class TestSaveAndActivate:
    def test_save_and_activate_scale_profile(self, engine):
        profile = engine.calibrate_scale(
            known_length=10.0, pixel_length=500.0, unit="cm"
        )
        path = engine.save_and_activate(profile)
        assert path.exists()
        assert engine.is_calibrated is True
        assert engine.active_profile is profile

    def test_save_and_activate_perspective_profile(
        self, engine, square_correspondences
    ):
        img_pts, rw_pts = square_correspondences
        profile = engine.calibrate_perspective(img_pts, rw_pts)
        engine.save_and_activate(profile)
        assert engine.is_calibrated is True

    def test_load_and_activate(self, engine, square_correspondences):
        img_pts, rw_pts = square_correspondences
        profile = engine.calibrate_perspective(img_pts, rw_pts)
        engine.save_and_activate(profile)

        # Re-activate from disk using a fresh manager path
        loaded = engine.load_and_activate(profile.profile_id)
        assert loaded.profile_id == profile.profile_id
        assert engine.is_calibrated is True

    def test_invalid_profile_not_activated(self, engine):
        # Build a broken scale profile (zero scale) and try to activate.
        broken = engine.calibrate_scale(known_length=10.0, pixel_length=500.0)
        broken.pixels_per_unit = 0.0
        with pytest.raises(ProfileValidationError):
            engine.save_and_activate(broken)
        assert engine.is_calibrated is False


# ---------------------------------------------------------------------------
# Coordinate transformation via engine
# ---------------------------------------------------------------------------

class TestEngineCoordinateTransformation:
    def test_transform_to_plane(self, engine, square_correspondences):
        img_pts, rw_pts = square_correspondences
        profile = engine.calibrate_perspective(img_pts, rw_pts)
        engine.save_and_activate(profile)

        result = engine.transform_to_plane(
            np.array([[100.0, 100.0], [300.0, 300.0]])
        )
        np.testing.assert_allclose(result, [[0.0, 0.0], [10.0, 10.0]], atol=1e-6)

    def test_transform_to_image(self, engine, square_correspondences):
        img_pts, rw_pts = square_correspondences
        profile = engine.calibrate_perspective(img_pts, rw_pts)
        engine.save_and_activate(profile)

        result = engine.transform_to_image(
            np.array([[0.0, 0.0], [10.0, 10.0]])
        )
        np.testing.assert_allclose(
            result, [[100.0, 100.0], [300.0, 300.0]], atol=1e-6
        )

    def test_transform_requires_active_perspective(self, engine):
        with pytest.raises(CoordinateTransformError):
            engine.transform_to_plane([[0.0, 0.0]])

    def test_scale_profile_cannot_transform(self, engine):
        profile = engine.calibrate_scale(known_length=10.0, pixel_length=500.0)
        engine.save_and_activate(profile)
        with pytest.raises(CoordinateTransformError):
            engine.transform_to_plane([[0.0, 0.0]])


# ---------------------------------------------------------------------------
# Perspective correction via engine
# ---------------------------------------------------------------------------

class TestEnginePerspectiveCorrection:
    def test_correct_image_with_active_profile(
        self, engine, square_correspondences
    ):
        img_pts, rw_pts = square_correspondences
        profile = engine.calibrate_perspective(img_pts, rw_pts)
        engine.save_and_activate(profile)

        image = np.full((400, 400, 3), 128, dtype=np.uint8)
        corrected = engine.correct_image(image, output_size=(200, 200))
        assert corrected.shape == (200, 200, 3)
        # Original image is untouched.
        np.testing.assert_array_equal(image, np.full((400, 400, 3), 128, dtype=np.uint8))

    def test_correct_image_requires_perspective_profile(self, engine):
        profile = engine.calibrate_scale(known_length=10.0, pixel_length=500.0)
        engine.save_and_activate(profile)
        with pytest.raises(CalibrationError):
            engine.correct_image(np.zeros((10, 10, 3), dtype=np.uint8))
