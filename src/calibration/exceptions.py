"""
calibration.exceptions
----------------------
Custom exception hierarchy for the calibration package (Phase 6).

All exceptions inherit from CalibrationError, the base catch-all for the
whole calibration subsystem.  Callers that want coarse-grained error
handling catch CalibrationError; those that need to distinguish
individual failure modes catch the specific sub-class.

Hierarchy
---------
CalibrationError
├── CalibrationConfigError
├── InvalidScaleError
├── HomographyError
├── PerspectiveCorrectionError
├── CoordinateTransformError
├── CalibrationValidationError
├── ProfileError
│   ├── ProfileValidationError
│   ├── ProfileStorageError
│   └── ProfileNotFoundError
└── CalibrationVisualizationError
"""


class CalibrationError(Exception):
    """
    Base exception for all camera-calibration failures.

    Raise this directly only when no more-specific sub-class applies.
    """


class CalibrationConfigError(CalibrationError):
    """
    Raised when the calibration configuration contains invalid or
    logically incompatible values.

    Covers:
    - Unknown measurement units.
    - Non-positive RANSAC thresholds.
    - Invalid output dimensions.
    """


class InvalidScaleError(CalibrationError):
    """
    Raised when a scale calibration cannot be computed.

    Covers:
    - Non-positive known reference lengths.
    - Non-positive pixel distances.
    - Division-by-zero conditions that cannot be resolved.
    """


class HomographyError(CalibrationError):
    """
    Raised when a homography cannot be computed or is unusable.

    Covers:
    - Fewer than four point correspondences.
    - Malformed point arrays.
    - Degenerate (singular or non-finite) matrices returned by
      ``cv2.findHomography``.
    """


class PerspectiveCorrectionError(CalibrationError):
    """
    Raised when perspective correction cannot be applied.

    Covers:
    - Invalid or non-finite homography matrices.
    - Empty or malformed input images.
    - Invalid output dimensions.
    """


class CoordinateTransformError(CalibrationError):
    """
    Raised when a coordinate transformation fails.

    Covers:
    - Malformed point inputs.
    - Missing or singular homographies.
    - Missing inverse transformations where an inverse is required.
    """


class CalibrationValidationError(CalibrationError):
    """
    Raised when calibration data fails structural or geometric
    validation and the caller requested strict behaviour.

    Covers:
    - Duplicate or nearly-identical calibration points.
    - Collinear or geometrically unsuitable point configurations.
    - Excessive reprojection error.
    - Non-positive scale values or reference dimensions.
    """


class ProfileError(CalibrationError):
    """Base exception for calibration-profile handling failures."""


class ProfileValidationError(ProfileError):
    """
    Raised when a profile fails validation before activation.

    A profile in this state must never become the active calibration.
    """


class ProfileStorageError(ProfileError):
    """
    Raised when a profile cannot be saved to or loaded from disk.

    Covers:
    - Unwritable storage directories.
    - Corrupted or malformed JSON profile files.
    - Schema mismatches between file contents and the profile model.
    """


class ProfileNotFoundError(ProfileError):
    """Raised when a referenced profile does not exist in storage."""


class CalibrationVisualizationError(CalibrationError):
    """
    Raised when calibration visualization cannot be produced.

    Covers:
    - Unsupported image formats.
    - Failure inside the OpenCV drawing routines.
    - Overlays referencing points outside the image.
    """
