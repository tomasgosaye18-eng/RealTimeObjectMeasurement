"""
measurement.exceptions
----------------------
Custom exception hierarchy for the Phase 7 measurement package.

All exceptions inherit from MeasurementError, which is the base
catch-all for the entire measurement subsystem.  Callers that want
coarse-grained error handling catch MeasurementError; those that need
to distinguish individual failure modes catch the specific sub-class.

Hierarchy
---------
MeasurementError
├── MeasurementConfigError
├── CalibrationRequiredError
├── InvalidCalibrationError
├── DimensionCalculationError
├── AreaCalculationError
├── PerimeterCalculationError
├── CoordinateMeasurementError
├── UnitConversionError
├── MeasurementValidationError
└── MeasurementVisualizationError
"""


class MeasurementError(Exception):
    """
    Base exception for all measurement-engine failures.

    Raise this directly only when no more-specific sub-class applies.
    """


class MeasurementConfigError(MeasurementError):
    """
    Raised when the measurement configuration contains invalid or
    logically incompatible values.

    Covers:
    - Unsupported measurement units.
    - Non-positive minimum object size.
    - Invalid precision values.
    """


class CalibrationRequiredError(MeasurementError):
    """
    Raised when physical measurement is requested but no valid
    calibration profile is available.

    This is not an error in the measurement engine — it is a signal
    that calibration must be performed first.  It should never be
    silently swallowed and replaced with a zero or pixel measurement.
    """


class InvalidCalibrationError(MeasurementError):
    """
    Raised when a calibration profile is present but cannot be used.

    Covers:
    - Profile status is INVALID.
    - Profile validation has errors.
    - Profile is missing method-specific data (pixels_per_unit or
      homography) that it claims to have.
    - Profile unit is unsupported.
    """


class DimensionCalculationError(MeasurementError):
    """
    Raised when width or height calculation fails.

    Covers:
    - Degenerate or zero-area bounding boxes.
    - Non-finite calculated dimensions.
    - Coordinate transformation failure during planar measurement.
    """


class AreaCalculationError(MeasurementError):
    """
    Raised when area calculation fails.

    Covers:
    - Degenerate contours (fewer than three points).
    - Non-finite area values.
    - Coordinate transformation failure.
    - Contour with zero area after transformation.
    """


class PerimeterCalculationError(MeasurementError):
    """
    Raised when perimeter calculation fails.

    Covers:
    - Empty contours.
    - Non-finite perimeter values.
    - Coordinate transformation failure.
    """


class CoordinateMeasurementError(MeasurementError):
    """
    Raised when object position measurement fails.

    Covers:
    - Center coordinate transformation failure.
    - Boundary coordinate transformation failure.
    - Non-finite transformed coordinates.
    """


class UnitConversionError(MeasurementError):
    """
    Raised when unit conversion cannot be performed.

    Covers:
    - Unsupported source or target unit.
    - Applying a length conversion factor to an area value without
      squaring (detected at the API level to prevent silent errors).
    - Non-finite input values.
    """


class MeasurementValidationError(MeasurementError):
    """
    Raised when measurement input validation fails and strict mode is
    active.

    Covers:
    - Invalid object bounding box.
    - Insufficient contour points.
    - Non-finite or negative calculated result.
    """


class MeasurementVisualizationError(MeasurementError):
    """
    Raised when annotation drawing fails.

    Covers:
    - Invalid or None image arrays.
    - Incompatible image shapes or dtypes.
    - OpenCV drawing failures.
    """
