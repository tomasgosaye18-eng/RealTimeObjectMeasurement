"""
measurement.measurement_converter
---------------------------------
Unit conversion for physical lengths and areas (Phase 7).

The converter is deliberately strict: length and area conversions
are separate APIs, and an unsupported unit raises
UnitConversionError rather than being passed through.  Internally
all conversions go through the millimetre base defined by the Phase 6
calibration configuration (``UNIT_TO_MM``), so length and area
factors stay consistent by construction.

Length units: mm, cm, m, in
Area units : mm2, cm2, m2, in2

Usage
-----
    from src.measurement.measurement_converter import UnitConverter

    UnitConverter.convert_length(10.0, "cm", "mm")   # 100.0
    UnitConverter.convert_area(50.0, "cm2", "mm2")  # 5000.0
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

from src.calibration.calibration_config import UNIT_TO_MM
from src.measurement.exceptions import UnitConversionError
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Unit tables
# ---------------------------------------------------------------------------

LENGTH_UNITS: Tuple[str, ...] = ("mm", "cm", "m", "in")

AREA_UNITS: Tuple[str, ...] = ("mm2", "cm2", "m2", "in2")

#: Millimetre-equivalent of each area unit (mm²).
AREA_UNIT_TO_MM2: Dict[str, float] = {
    "mm2": 1.0,
    "cm2": 100.0,
    "m2": 1_000_000.0,
    "in2": 645.16,
}

#: Mapping from a length unit to its squared area unit.
LENGTH_TO_AREA_UNIT: Dict[str, str] = {
    "mm": "mm2",
    "cm": "cm2",
    "m": "m2",
    "in": "in2",
}

#: Mapping from an area unit back to its base length unit.
AREA_TO_LENGTH_UNIT: Dict[str, str] = {
    v: k for k, v in LENGTH_TO_AREA_UNIT.items()
}

#: Pretty-print suffixes.
AREA_UNIT_LABEL: Dict[str, str] = {
    "mm2": "mm²",
    "cm2": "cm²",
    "m2": "m²",
    "in2": "in²",
}


# ---------------------------------------------------------------------------
# Converter
# ---------------------------------------------------------------------------

class UnitConverter:
    """
    Stateless helper converting between supported physical units.

    All methods are static so the class doubles as a namespace; no
    instance state is required or possible.
    """

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_length_unit(unit: str) -> None:
        if unit not in UNIT_TO_MM:
            raise UnitConversionError(
                f"Unsupported length unit {unit!r}. "
                f"Supported units: {list(LENGTH_UNITS)}."
            )

    @staticmethod
    def _validate_area_unit(unit: str) -> None:
        if unit not in AREA_UNIT_TO_MM2:
            raise UnitConversionError(
                f"Unsupported area unit {unit!r}. "
                f"Supported units: {list(AREA_UNITS)}."
            )

    @staticmethod
    def _validate_finite(value: float, name: str) -> None:
        if not math.isfinite(value):
            raise UnitConversionError(
                f"Cannot convert non-finite {name} value {value!r}."
            )

    # ------------------------------------------------------------------
    # Length conversion
    # ------------------------------------------------------------------

    @staticmethod
    def convert_length(value: float, from_unit: str, to_unit: str) -> float:
        """
        Convert a length between two supported units.

        Parameters
        ----------
        value : float
            Length expressed in ``from_unit``.
        from_unit, to_unit : str
            One of ``mm``, ``cm``, ``m``, ``in``.

        Returns
        -------
        float
            The same length expressed in ``to_unit``.

        Raises
        ------
        UnitConversionError
            If either unit is unsupported or the value is not
            finite.
        """
        UnitConverter._validate_finite(value, "length")
        UnitConverter._validate_length_unit(from_unit)
        UnitConverter._validate_length_unit(to_unit)
        mm_value = value * UNIT_TO_MM[from_unit]
        result = mm_value / UNIT_TO_MM[to_unit]
        logger.debug(
            "Length conversion: %s %s -> %.6f %s.",
            value, from_unit, result, to_unit,
        )
        return result

    # ------------------------------------------------------------------
    # Area conversion
    # ------------------------------------------------------------------

    @staticmethod
    def convert_area(value: float, from_unit: str, to_unit: str) -> float:
        """
        Convert an area between two supported square units.

        The length factor is squared explicitly, so
        ``convert_area(50, "cm2", "mm2")`` returns 5000, not 500.

        Parameters
        ----------
        value : float
            Area expressed in ``from_unit``.
        from_unit, to_unit : str
            One of ``mm2``, ``cm2``, ``m2``, ``in2``.

        Returns
        -------
        float
            The same area expressed in ``to_unit``.

        Raises
        ------
        UnitConversionError
            If either unit is unsupported or the value is not
            finite.
        """
        UnitConverter._validate_finite(value, "area")
        UnitConverter._validate_area_unit(from_unit)
        UnitConverter._validate_area_unit(to_unit)
        mm2_value = value * AREA_UNIT_TO_MM2[from_unit]
        result = mm2_value / AREA_UNIT_TO_MM2[to_unit]
        logger.debug(
            "Area conversion: %s %s -> %.6f %s.",
            value, from_unit, result, to_unit,
        )
        return result

    # ------------------------------------------------------------------
    # Cross-dimension guards
    # ------------------------------------------------------------------

    @staticmethod
    def length_to_area_unit(length_unit: str) -> str:
        """
        Return the area unit corresponding to a length unit.

        Raises
        ------
        UnitConversionError
            If ``length_unit`` is unsupported.
        """
        UnitConverter._validate_length_unit(length_unit)
        return LENGTH_TO_AREA_UNIT[length_unit]

    @staticmethod
    def area_to_length_unit(area_unit: str) -> str:
        """
        Return the length unit corresponding to an area unit.

        Raises
        ------
        UnitConversionError
            If ``area_unit`` is unsupported.
        """
        UnitConverter._validate_area_unit(area_unit)
        return AREA_TO_LENGTH_UNIT[area_unit]

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @staticmethod
    def format_length(value: float, unit: str, precision: int = 2) -> str:
        """Format a length with its unit, e.g. ``"10.50 cm"``."""
        UnitConverter._validate_length_unit(unit)
        return f"{value:.{precision}f} {unit}"

    @staticmethod
    def format_area(value: float, unit: str, precision: int = 2) -> str:
        """Format an area with its unit, e.g. ``"54.60 cm²"``."""
        UnitConverter._validate_area_unit(unit)
        label = AREA_UNIT_LABEL.get(unit, unit)
        return f"{value:.{precision}f} {label}"
