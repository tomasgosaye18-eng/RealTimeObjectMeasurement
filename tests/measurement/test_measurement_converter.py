"""Tests for src.measurement.measurement_converter."""

import math

import pytest

from src.measurement.exceptions import UnitConversionError
from src.measurement.measurement_converter import UnitConverter


class TestLengthConversion:
    """Unit conversion between length units."""

    def test_mm_to_cm(self):
        result = UnitConverter.convert_length(100.0, "mm", "cm")
        assert result == pytest.approx(10.0)

    def test_cm_to_mm(self):
        result = UnitConverter.convert_length(10.0, "cm", "mm")
        assert result == pytest.approx(100.0)

    def test_cm_to_m(self):
        result = UnitConverter.convert_length(100.0, "cm", "m")
        assert result == pytest.approx(1.0)

    def test_m_to_cm(self):
        result = UnitConverter.convert_length(1.0, "m", "cm")
        assert result == pytest.approx(100.0)

    def test_in_to_cm(self):
        result = UnitConverter.convert_length(1.0, "in", "cm")
        assert result == pytest.approx(2.54)

    def test_cm_to_in(self):
        result = UnitConverter.convert_length(2.54, "cm", "in")
        assert result == pytest.approx(1.0)

    def test_same_unit_identity(self):
        result = UnitConverter.convert_length(42.0, "cm", "cm")
        assert result == pytest.approx(42.0)

    def test_unsupported_from_unit(self):
        with pytest.raises(UnitConversionError, match="Unsupported length unit"):
            UnitConverter.convert_length(10.0, "km", "cm")

    def test_unsupported_to_unit(self):
        with pytest.raises(UnitConversionError, match="Unsupported length unit"):
            UnitConverter.convert_length(10.0, "cm", "ft")

    def test_non_finite_value(self):
        with pytest.raises(UnitConversionError, match="non-finite"):
            UnitConverter.convert_length(math.inf, "cm", "mm")


class TestAreaConversion:
    """Unit conversion between area units."""

    def test_cm2_to_mm2(self):
        result = UnitConverter.convert_area(50.0, "cm2", "mm2")
        assert result == pytest.approx(5000.0)

    def test_mm2_to_cm2(self):
        result = UnitConverter.convert_area(5000.0, "mm2", "cm2")
        assert result == pytest.approx(50.0)

    def test_m2_to_cm2(self):
        result = UnitConverter.convert_area(1.0, "m2", "cm2")
        assert result == pytest.approx(10000.0)

    def test_cm2_to_m2(self):
        result = UnitConverter.convert_area(10000.0, "cm2", "m2")
        assert result == pytest.approx(1.0)

    def test_in2_to_cm2(self):
        result = UnitConverter.convert_area(1.0, "in2", "cm2")
        assert result == pytest.approx(6.4516, rel=1e-3)

    def test_same_area_unit_identity(self):
        result = UnitConverter.convert_area(123.0, "cm2", "cm2")
        assert result == pytest.approx(123.0)

    def test_unsupported_area_unit(self):
        with pytest.raises(UnitConversionError, match="Unsupported area unit"):
            UnitConverter.convert_area(10.0, "km2", "cm2")

    def test_non_finite_area_value(self):
        with pytest.raises(UnitConversionError, match="non-finite"):
            UnitConverter.convert_area(float("nan"), "cm2", "mm2")


class TestUnitHelpers:
    """Helper methods."""

    def test_length_to_area_unit(self):
        assert UnitConverter.length_to_area_unit("cm") == "cm2"
        assert UnitConverter.length_to_area_unit("mm") == "mm2"
        assert UnitConverter.length_to_area_unit("m") == "m2"
        assert UnitConverter.length_to_area_unit("in") == "in2"

    def test_area_to_length_unit(self):
        assert UnitConverter.area_to_length_unit("cm2") == "cm"
        assert UnitConverter.area_to_length_unit("mm2") == "mm"

    def test_format_length(self):
        result = UnitConverter.format_length(10.5, "cm", precision=2)
        assert result == "10.50 cm"

    def test_format_area(self):
        result = UnitConverter.format_area(54.6, "cm2", precision=2)
        assert result == "54.60 cm²"
