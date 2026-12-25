"""
calibration.scale_calibrator
----------------------------
Reference-object-based scale calibration (Phase 6, Approach A).

A single scale factor (pixels per physical unit) is derived from a
reference object of *known* physical length whose pixel extent has
been measured in the image:

    pixels_per_unit = measured_reference_pixels / known_reference_length
    real_world_length = pixel_length / pixels_per_unit

Applicability
-------------
A single scale factor is reliable **only** when the measured surface is
approximately planar, the camera optical axis is approximately
perpendicular to that surface, and all objects of interest lie on (or
very near) that plane.  For scenes with significant perspective
distortion or objects at different depths, use the perspective
(homography) calibration in :mod:`homography_calculator` instead.  A
homography also maps points on a single plane and cannot remove
depth-dependent distortion from objects at different heights.

Usage
-----
    from src.calibration.scale_calibrator import ScaleCalibrator

    calibrator = ScaleCalibrator(unit="cm")
    result = calibrator.calibrate(known_length=10.0, pixel_length=500.0)
    print(result.pixels_per_unit)   # 50.0 px/cm
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from src.calibration.calibration_config import (
    CalibrationConfig,
    UNIT_TO_MM,
    supported_units,
)
from src.calibration.exceptions import InvalidScaleError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------

@dataclass
class ScaleCalibrationResult:
    """
    Immutable outcome of a successful scale calibration.

    Attributes
    ----------
    pixels_per_unit : float
        Scale factor — how many pixels correspond to one unit of
        ``unit`` on the reference plane.
    unit : str
        Physical unit of the scale (``mm``, ``cm``, ``m``, ``in``).
    known_length : float
        Physical length of the reference object, in ``unit``.
    pixel_length : float
        Measured image extent of the reference object, in pixels.
    created_at : str
        ISO-8601 creation timestamp.
    """

    pixels_per_unit: float
    unit: str
    known_length: float
    pixel_length: float
    created_at: str

    def pixels_to_length(self, pixel_length: float) -> float:
        """
        Convert an image-pixel length to a real-world length in ``unit``.

        Parameters
        ----------
        pixel_length : float
            Length measured in the image, in pixels.

        Returns
        -------
        float
            Real-world length in the calibration unit.

        Raises
        ------
        InvalidScaleError
            If *pixel_length* is negative.
        """
        if pixel_length < 0:
            raise InvalidScaleError(
                f"pixel_length must be >= 0, got {pixel_length}."
            )
        return pixel_length / self.pixels_per_unit

    def length_to_pixels(self, real_length: float) -> float:
        """
        Convert a real-world length (in ``unit``) to image pixels.

        Raises
        ------
        InvalidScaleError
            If *real_length* is negative.
        """
        if real_length < 0:
            raise InvalidScaleError(
                f"real_length must be >= 0, got {real_length}."
            )
        return real_length * self.pixels_per_unit

    def as_dict(self) -> dict:
        """Return a plain-dict representation (for profile storage)."""
        return {
            "pixels_per_unit": self.pixels_per_unit,
            "unit": self.unit,
            "known_length": self.known_length,
            "pixel_length": self.pixel_length,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# ScaleCalibrator
# ---------------------------------------------------------------------------

class ScaleCalibrator:
    """
    Computes a pixels-per-unit scale from a known reference object.

    The calibrator is stateless between calls; every ``calibrate``
    invocation validates its inputs independently.
    """

    def __init__(self, config: Optional[CalibrationConfig] = None) -> None:
        """
        Parameters
        ----------
        config : CalibrationConfig, optional
            Shared calibration configuration.  When omitted, a default
            configuration is created.
        """
        self._config = config if config is not None else CalibrationConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def unit(self) -> str:
        """Default unit of this calibrator."""
        return self._config.unit

    def validate_inputs(
        self, known_length: float, pixel_length: float, unit: str
    ) -> None:
        """
        Validate scale-calibration inputs.

        Raises
        ------
        InvalidScaleError
            If the reference length or pixel distance is not positive,
            or the unit is unsupported.
        """
        if unit not in UNIT_TO_MM:
            raise InvalidScaleError(
                f"Unsupported unit {unit!r}. Supported units: {sorted(UNIT_TO_MM)}."
            )
        if known_length is None or not isinstance(known_length, (int, float)):
            raise InvalidScaleError(
                f"known_length must be a number, got {known_length!r}."
            )
        if pixel_length is None or not isinstance(pixel_length, (int, float)):
            raise InvalidScaleError(
                f"pixel_length must be a number, got {pixel_length!r}."
            )
        if known_length <= 0:
            raise InvalidScaleError(
                f"known_length must be positive, got {known_length}. "
                "A zero-length reference object cannot define a scale."
            )
        if pixel_length <= 0:
            raise InvalidScaleError(
                f"pixel_length must be positive, got {pixel_length}. "
                "A zero-pixel reference measurement would divide by zero."
            )

    def calibrate(
        self,
        known_length: float,
        pixel_length: float,
        unit: Optional[str] = None,
    ) -> ScaleCalibrationResult:
        """
        Compute a pixels-per-unit scale from a reference object.

        Parameters
        ----------
        known_length : float
            Physical length of the reference object (in *unit*).
            Example: a credit card is 8.56 cm wide.
        pixel_length : float
            Measured image extent of the reference object, in pixels.
        unit : str, optional
            Physical unit override.  Defaults to the configured unit.

        Returns
        -------
        ScaleCalibrationResult
            Contains ``pixels_per_unit`` and the calibration inputs.

        Raises
        ------
        InvalidScaleError
            On invalid inputs (non-positive lengths, unknown unit).

        Example
        -------
            result = ScaleCalibrator().calibrate(
                known_length=10.0, pixel_length=500.0, unit="cm"
            )
            assert result.pixels_per_unit == 50.0
        """
        selected_unit = unit if unit is not None else self._config.unit
        self.validate_inputs(known_length, pixel_length, selected_unit)

        pixels_per_unit = float(pixel_length) / float(known_length)

        logger.info(
            "Scale calibration: %s px / %s %s = %.4f px per %s.",
            pixel_length, known_length, selected_unit,
            pixels_per_unit, selected_unit,
        )

        return ScaleCalibrationResult(
            pixels_per_unit=pixels_per_unit,
            unit=selected_unit,
            known_length=float(known_length),
            pixel_length=float(pixel_length),
            created_at=datetime.now().isoformat(),
        )
