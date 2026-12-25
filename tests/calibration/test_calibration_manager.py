"""
tests.calibration.test_calibration_manager
--------------------------------------------
Unit tests for src.calibration.calibration_manager.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.calibration.calibration_manager import CalibrationManager
from src.calibration.calibration_profile import (
    CalibrationMethod,
    CalibrationProfile,
    CalibrationStatus,
)
from src.calibration.calibration_validator import ValidationResult
from src.calibration.exceptions import (
    ProfileNotFoundError,
    ProfileStorageError,
    ProfileValidationError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_scale_profile(profile_id: str = "cal_scale_1") -> CalibrationProfile:
    return CalibrationProfile(
        profile_id=profile_id,
        name="scale profile",
        method=CalibrationMethod.SCALE,
        unit="cm",
        reference_length=10.0,
        reference_pixel_length=500.0,
        pixels_per_unit=50.0,
        status=CalibrationStatus.VALID,
    )


def make_perspective_profile(
    profile_id: str = "cal_persp_1",
) -> CalibrationProfile:
    return CalibrationProfile(
        profile_id=profile_id,
        name="perspective profile",
        method=CalibrationMethod.PERSPECTIVE,
        unit="cm",
        homography=np.eye(3),
        plane_size=(800, 600),
        status=CalibrationStatus.VALID,
    )


@pytest.fixture()
def manager(tmp_path) -> CalibrationManager:
    return CalibrationManager(profiles_dir=tmp_path / "profiles")


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

class TestSaveLoad:
    def test_save_creates_file(self, manager):
        profile = make_scale_profile()
        path = manager.save(profile)
        assert path.exists()
        assert path.name == "cal_scale_1.json"

    def test_load_restores_profile(self, manager):
        manager.save(make_scale_profile())
        loaded = manager.load("cal_scale_1")
        assert loaded.profile_id == "cal_scale_1"
        assert loaded.pixels_per_unit == pytest.approx(50.0)

    def test_load_missing_raises(self, manager):
        with pytest.raises(ProfileNotFoundError):
            manager.load("nonexistent")

    def test_load_malformed_json_raises(self, manager):
        bad = manager.profiles_dir / "bad.json"
        bad.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ProfileStorageError):
            manager.load("bad")

    def test_load_schema_missing_keys_raises(self, manager):
        bad = manager.profiles_dir / "bad2.json"
        bad.write_text(json.dumps({"unrelated": 1}), encoding="utf-8")
        with pytest.raises(ProfileStorageError):
            manager.load("bad2")

    def test_load_from_path(self, manager):
        profile = make_perspective_profile()
        path = manager.save(profile)
        loaded = manager.load_from_path(path)
        assert loaded.method is CalibrationMethod.PERSPECTIVE

    def test_load_from_missing_path_raises(self, manager):
        with pytest.raises(ProfileNotFoundError):
            manager.load_from_path(manager.profiles_dir / "ghost.json")


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------

class TestListing:
    def test_list_profiles_empty(self, manager):
        assert manager.list_profiles() == []

    def test_list_profiles(self, manager):
        manager.save(make_scale_profile("cal_a"))
        manager.save(make_perspective_profile("cal_b"))
        listed = manager.list_profiles()
        assert "cal_a" in listed
        assert "cal_b" in listed
        assert len(listed) == 2

    def test_list_profiles_with_summary(self, manager):
        manager.save(make_scale_profile("cal_a"))
        summaries = manager.list_profiles_with_summary()
        assert "cal_a" in summaries
        assert "px/cm" in summaries["cal_a"]


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------

class TestDeletion:
    def test_delete_removes_file(self, manager):
        manager.save(make_scale_profile("cal_a"))
        manager.delete("cal_a")
        assert manager.list_profiles() == []

    def test_delete_missing_raises(self, manager):
        with pytest.raises(ProfileNotFoundError):
            manager.delete("ghost")

    def test_deleting_active_profile_clears_it(self, manager):
        profile = make_scale_profile("cal_active")
        manager.save(profile)
        manager.activate(profile)
        assert manager.is_calibrated is True
        manager.delete("cal_active")
        assert manager.is_calibrated is False
        assert manager.active_profile is None


# ---------------------------------------------------------------------------
# Validation before activation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_valid_scale_profile_passes(self, manager):
        assert manager.validate_profile(make_scale_profile()) is True

    def test_valid_perspective_profile_passes(self, manager):
        assert manager.validate_profile(make_perspective_profile()) is True

    def test_zero_ppu_fails(self, manager):
        broken = make_scale_profile()
        broken.pixels_per_unit = 0.0
        assert manager.validate_profile(broken) is False
        assert broken.status is CalibrationStatus.INVALID

    def test_missing_homography_fails(self, manager):
        broken = make_perspective_profile()
        broken.homography = None
        assert manager.validate_profile(broken) is False

    def test_singular_homography_fails(self, manager):
        broken = make_perspective_profile()
        broken.homography = np.zeros((3, 3))
        broken.inverse_homography = None
        assert manager.validate_profile(broken) is False


# ---------------------------------------------------------------------------
# Activation
# ---------------------------------------------------------------------------

class TestActivation:
    def test_activate_valid_profile(self, manager):
        profile = make_scale_profile()
        manager.activate(profile)
        assert manager.active_profile is profile
        assert manager.is_calibrated is True
        assert profile.status is CalibrationStatus.ACTIVE

    def test_activate_perspective_profile(self, manager):
        profile = make_perspective_profile()
        manager.activate(profile)
        assert manager.is_calibrated is True

    def test_activate_invalid_profile_raises(self, manager):
        broken = make_scale_profile()
        broken.pixels_per_unit = -5.0
        with pytest.raises(ProfileValidationError):
            manager.activate(broken)
        assert manager.is_calibrated is False

    def test_activate_profile_missing_homography_raises(self, manager):
        broken = make_perspective_profile()
        broken.homography = None
        with pytest.raises(ProfileValidationError):
            manager.activate(broken)

    def test_deactivate(self, manager):
        profile = make_scale_profile()
        manager.activate(profile)
        manager.deactivate()
        assert manager.active_profile is None
        assert manager.is_calibrated is False

    def test_initial_state_uncalibrated(self, manager):
        assert manager.is_calibrated is False
        assert manager.active_profile is None
