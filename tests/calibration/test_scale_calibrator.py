"""
tests.calibration.test_scale_calibrator
----------------------------------------
Unit tests for src.calibration.scale_calibrator.ScaleCalibrator
and ScaleCalibrationResult.
"""

from __future__ import annotations

import pytest

from src.calibration.scale_calibrator import ScaleCalibrator, ScaleCalibrationResult
from src.calibration.exceptions import InvalidScaleError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def calibrator() -> ScaleCalibrator:
    return ScaleCalibrator()


# ---------------------------------------------------------------------------
# Valid calibration
# ---------------------------------------------------------------------------

class TestValidScaleCalibration:
    def test_pixels_per_unit_calculation(self, calibrator):
        """50 px / 1 cm = 50 px per cm."""
        result = calibrator.calibrate(known_length=1.0, pixel_length=50.0, unit="cm")
        assert result.pixels_per_unit == pytest.approx(50.0)

    def test_pixels_per_unit_fractional(self, calibrator):
        """10 cm reference at 500 px → 50 px/cm."""
        result = calibrator.calibrate(known_length=10.0, pixel_length=500.0, unit="cm")
        assert result.pixels_per_unit == pytest.approx(50.0)

    def test_unit_stored_correctly(self, calibrator):
        result = calibrator.calibrate(known_length=10.0, pixel_length=500.0, unit="mm")
        assert result.unit == "mm"

    def test_known_length_stored(self, calibrator):
        result = calibrator.calibrate(known_length=10.0, pixel_length=500.0)
        assert result.known_length == pytest.approx(10.0)

    def test_pixel_length_stored(self, calibrator):
        result = calibrator.calibrate(known_length=10.0, pixel_length=500.0)
        assert result.pixel_length == pytest.approx(500.0)

    def test_created_at_is_set(self, calibrator):
        result = calibrator.calibrate(known_length=10.0, pixel_length=500.0)
        assert result.created_at

    def test_as_dict_contains_pixels_per_unit(self, calibrator):
        result = calibrator.calibrate(known_length=10.0, pixel_length=500.0, unit="cm")
        d = result.as_dict()
        assert "pixels_per_unit" in d
        assert d["pixels_per_unit"] == pytest.approx(50.0)

    def test_mm_unit(self, calibrator):
        result = calibrator.calibrate(known_length=25.4, pixel_length=100.0, unit="mm")
        assert result.pixels_per_unit == pytest.approx(100.0 / 25.4)

    def test_inch_unit(self, calibrator):
        result = calibrator.calibrate(known_length=1.0, pixel_length=72.0, unit="in")
        assert result.pixels_per_unit == pytest.approx(72.0)

    def test_default_unit_is_cm(self, calibrator):
        result = calibrator.calibrate(known_length=5.0, pixel_length=250.0)
        assert result.unit == "cm"


# ---------------------------------------------------------------------------
# Invalid inputs — zero / negative
# ---------------------------------------------------------------------------

class TestInvalidScaleInputs:
    def test_zero_known_length_raises(self, calibrator):
        with pytest.raises(InvalidScaleError, match="known_length"):
            calibrator.calibrate(known_length=0.0, pixel_length=500.0)

    def test_negative_known_length_raises(self, calibrator):
        with pytest.raises(InvalidScaleError):
            calibrator.calibrate(known_length=-5.0, pixel_length=500.0)

    def test_zero_pixel_length_raises(self, calibrator):
        with pytest.raises(InvalidScaleError, match="pixel_length"):
            calibrator.calibrate(known_length=10.0, pixel_length=0.0)

    def test_negative_pixel_length_raises(self, calibrator):
        with pytest.raises(InvalidScaleError):
            calibrator.calibrate(known_length=10.0, pixel_length=-100.0)

    def test_unsupported_unit_raises(self, calibrator):
        with pytest.raises(InvalidScaleError, match="unit"):
            calibrator.calibrate(known_length=10.0, pixel_length=500.0, unit="furlong")


# ---------------------------------------------------------------------------
# ScaleCalibrationResult methods
# ---------------------------------------------------------------------------

class TestScaleCalibrationResultConversions:
    @pytest.fixture()
    def result(self, calibrator) -> ScaleCalibrationResult:
        return calibrator.calibrate(known_length=10.0, pixel_length=500.0, unit="cm")

    def test_pixels_to_length(self, result):
        # 500 px / 50 px/cm = 10 cm
        assert result.pixels_to_length(500.0) == pytest.approx(10.0)

    def test_pixels_to_length_zero(self, result):
        assert result.pixels_to_length(0.0) == pytest.approx(0.0)

    def test_length_to_pixels(self, result):
        # 5 cm * 50 px/cm = 250 px
        assert result.length_to_pixels(5.0) == pytest.approx(250.0)

    def test_negative_pixel_length_raises(self, result):
        with pytest.raises(InvalidScaleError):
            result.pixels_to_length(-10.0)

    def test_negative_real_length_raises(self, result):
        with pytest.raises(InvalidScaleError):
            result.length_to_pixels(-5.0)

    def test_round_trip(self, result):
        original_px = 123.0
        real = result.pixels_to_length(original_px)
        recovered_px = result.length_to_pixels(real)
        assert recovered_px == pytest.approx(original_px)
