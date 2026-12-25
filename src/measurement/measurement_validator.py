"""
measurement.measurement_validator
---------------------------------
Validation of measurement inputs and outputs (Phase 7).

MeasurementValidator performs two roles:

1. **Pre-calculation validation** — checks that the detection
   result, calibration profile, contours, and bounding boxes are
   structurally sound before any physical measurement is attempted.
2. **Post-calculation validation** — checks that computed
   dimensions, area, and perimeter are finite, positive, and
   physically plausible.

The validator never fabricates a zero result in place of a failed
measurement: it records an explicit failure reason and, when strict
mode is requested, raises ``MeasurementValidationError``.

Distinguishing failure states
------------------------------
- A *valid* near-zero geometric result (e.g. a very small object)
  passes validation.
- An *invalid* measurement (non-finite, negative, or inconsistent)
  fails with an explicit message.
- *Missing calibration* is reported separately via
  ``check_calibration`` and must short-circuit measurement, not
  produce zeros.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from src.calibration.calibration_profile import (
    CalibrationMethod,
    CalibrationProfile,
    CalibrationStatus,
)
from src.detection.detection_result import BoundingBox, DetectedObject
from src.measurement.exceptions import MeasurementValidationError
from src.measurement.measurement_config import MeasurementConfig
from src.measurement.measurement_converter import (
    AREA_UNITS,
    LENGTH_UNITS,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Minimum number of contour points required for a meaningful
# polygon (area / perimeter) computation.
MIN_CONTOUR_POINTS: int = 3


# ---------------------------------------------------------------------------
# Validation outcome model
# ---------------------------------------------------------------------------

@dataclass
class MeasurementValidationResult:
    """
    Outcome of a validation check (or a batch of related checks).

    Attributes
    ----------
    is_valid : bool
        True when no fatal problems were found.
    errors : list[str]
        Fatal problems — if any, ``is_valid`` is False.
    warnings : list[str]
        Non-fatal concerns worth surfacing to the user.
    """

    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True when no fatal errors were recorded."""
        return len(self.errors) == 0

    def add_error(self, message: str) -> None:
        """Record a fatal problem."""
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        """Record a non-fatal concern."""
        self.warnings.append(message)

    def extend(self, other: "MeasurementValidationResult") -> None:
        """Merge another validation outcome into this one."""
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)

    def as_dict(self) -> dict:
        """Return a JSON-serialisable view."""
        return {
            "is_valid": self.is_valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------

class MeasurementValidator:
    """
    Validates measurement inputs and outputs.

    The validator is stateless apart from its configuration; all
    checks are pure functions of their arguments.
    """

    def __init__(self, config: Optional[MeasurementConfig] = None) -> None:
        self._config = config or MeasurementConfig()

    @property
    def config(self) -> MeasurementConfig:
        """The active measurement configuration."""
        return self._config

    # ------------------------------------------------------------------
    # Calibration checks
    # ------------------------------------------------------------------

    def check_calibration(
        self, profile: Optional[CalibrationProfile]
    ) -> MeasurementValidationResult:
        """
        Validate that a calibration profile exists and is usable.

        Returns
        -------
        MeasurementValidationResult
            Errors describe precisely why the profile cannot be used
            (or why no profile was provided).  A profile with status
            INVALID or failed validation always fails this check.
        """
        result = MeasurementValidationResult()

        if profile is None:
            result.add_error("No calibration profile provided. "
                             "Calibration is required for physical "
                             "measurement.")
            return result

        if profile.status is CalibrationStatus.INVALID:
            result.add_error(
                f"Calibration profile {profile.profile_id!r} is marked "
                f"INVALID and cannot be used."
            )
            return result

        if not profile.validation.is_valid:
            result.add_error(
                f"Calibration profile {profile.profile_id!r} has "
                f"validation errors: {profile.validation.errors}."
            )
            return result

        if profile.unit not in LENGTH_UNITS:
            result.add_error(
                f"Calibration profile uses unsupported unit "
                f"{profile.unit!r}. Supported: {list(LENGTH_UNITS)}."
            )
            return result

        # Method-specific data.
        if profile.method is CalibrationMethod.SCALE:
            ppu = profile.pixels_per_unit
            if ppu is None or not math.isfinite(ppu) or ppu <= 0:
                result.add_error(
                    f"Scale profile {profile.profile_id!r} has an invalid "
                    f"pixels_per_unit value: {ppu!r}."
                )
        else:  # PERSPECTIVE
            homography = profile.homography
            if homography is None:
                result.add_error(
                    f"Perspective profile {profile.profile_id!r} has no "
                    f"homography matrix."
                )
            elif not isinstance(homography, np.ndarray) or not np.all(
                np.isfinite(homography)
            ):
                result.add_error(
                    f"Perspective profile {profile.profile_id!r} has a "
                    f"non-finite homography matrix."
                )

        if result.is_valid:
            logger.debug(
                "Calibration profile %s passed measurement validation.",
                profile.profile_id,
            )
        else:
            logger.warning(
                "Calibration validation failed: %s", result.errors
            )
        return result

    # ------------------------------------------------------------------
    # Object-level input checks
    # ------------------------------------------------------------------

    def check_bbox(self, bbox: Optional[BoundingBox]) -> MeasurementValidationResult:
        """
        Validate that a bounding box has positive dimensions.
        """
        result = MeasurementValidationResult()
        if bbox is None:
            result.add_error("Object has no bounding box.")
            return result
        if bbox.width <= 0:
            result.add_error(
                f"Bounding box width must be positive, got {bbox.width}."
            )
        if bbox.height <= 0:
            result.add_error(
                f"Bounding box height must be positive, got {bbox.height}."
            )
        return result

    def check_contour(
        self, contour: Optional[np.ndarray]
    ) -> MeasurementValidationResult:
        """
        Validate that a contour array is well-formed and has enough
        points for polygon measurement.

        A contour with 1–2 points is valid for point/line queries
        (e.g. centre estimation) but insufficient for area or
        perimeter; that case produces a warning, not an error, so
        callers can degrade gracefully.
        """
        result = MeasurementValidationResult()
        if contour is None:
            result.add_error("Object has no contour.")
            return result
        arr = np.asarray(contour)
        if arr.size == 0:
            result.add_error("Contour is empty.")
            return result
        if arr.ndim not in (2, 3):
            result.add_error(
                f"Contour array must be 2-D or 3-D, got shape {arr.shape}."
            )
            return result
        n_points = arr.reshape(-1, 2).shape[0]
        if n_points < MIN_CONTOUR_POINTS:
            result.add_warning(
                f"Contour has only {n_points} point(s); polygon "
                f"area and perimeter require at least "
                f"{MIN_CONTOUR_POINTS}."
            )
        return result

    def check_object(
        self, obj: Optional[DetectedObject]
    ) -> MeasurementValidationResult:
        """
        Validate a detected object as a whole (bbox + contour).
        """
        result = MeasurementValidationResult()
        if obj is None:
            result.add_error("Detected object is None.")
            return result
        result.extend(self.check_bbox(obj.bbox))
        result.extend(self.check_contour(obj.contour))
        if obj.contour_area < 0:
            result.add_error(
                f"Contour area is negative: {obj.contour_area}."
            )
        if obj.perimeter < 0:
            result.add_error(
                f"Contour perimeter is negative: {obj.perimeter}."
            )
        return result

    # ------------------------------------------------------------------
    # Output checks
    # ------------------------------------------------------------------

    def check_dimension(self, name: str, value: Optional[float]) -> MeasurementValidationResult:
        """
        Validate one computed linear dimension (width / height /
        perimeter).

        Near-zero positive values are accepted (a thin object may
        legitimately be tiny); zero, negative, non-finite, and None
        values are rejected.
        """
        result = MeasurementValidationResult()
        if value is None:
            result.add_error(f"{name} could not be computed.")
            return result
        if not math.isfinite(value):
            result.add_error(f"{name} is not finite: {value!r}.")
            return result
        if value < 0:
            result.add_error(f"{name} is negative: {value!r}.")
            return result
        if value == 0.0:
            result.add_error(f"{name} is exactly zero.")
        return result

    def check_area(self, area: Optional[float]) -> MeasurementValidationResult:
        """Validate a computed area value."""
        return self.check_dimension("Area", area)

    def check_measurement_values(
        self,
        width: Optional[float],
        height: Optional[float],
        area: Optional[float],
        perimeter: Optional[float],
    ) -> MeasurementValidationResult:
        """
        Validate the full set of computed values for one object.
        """
        result = MeasurementValidationResult()
        result.extend(self.check_dimension("Width", width))
        result.extend(self.check_dimension("Height", height))
        result.extend(self.check_area(area))
        result.extend(self.check_dimension("Perimeter", perimeter))
        # Cross-check: area must not exceed the width*height upper
        # bound implied by the bounding rectangle (with a generous
        # 5% tolerance for planar projection effects).
        if (
            result.is_valid
            and width is not None and height is not None
            and area is not None
            and width > 0 and height > 0
        ):
            upper_bound = width * height * 1.05
            if area > upper_bound:
                result.add_error(
                    f"Area {area:.4f} exceeds the bounding-rectangle "
                    f"upper bound {width * height:.4f} (w*h)."
                )
        return result

    # ------------------------------------------------------------------
    # Unit checks
    # ------------------------------------------------------------------

    def check_units(
        self, length_unit: str, area_unit: str
    ) -> MeasurementValidationResult:
        """Validate that the configured result units are supported."""
        result = MeasurementValidationResult()
        if length_unit not in LENGTH_UNITS:
            result.add_error(
                f"Unsupported length unit {length_unit!r}. "
                f"Supported: {list(LENGTH_UNITS)}."
            )
        if area_unit not in AREA_UNITS:
            result.add_error(
                f"Unsupported area unit {area_unit!r}. "
                f"Supported: {list(AREA_UNITS)}."
            )
        return result

    # ------------------------------------------------------------------
    # Strict mode
    # ------------------------------------------------------------------

    def raise_if_invalid(
        self, result: MeasurementValidationResult, context: str = ""
    ) -> None:
        """
        Raise ``MeasurementValidationError`` when a validation result
        contains fatal errors.  Used in strict mode by the engine.
        """
        if not result.is_valid:
            message = (
                f"{context}: " if context else ""
            ) + "; ".join(result.errors)
            raise MeasurementValidationError(message)
