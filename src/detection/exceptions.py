"""
detection.exceptions
--------------------
Custom exception hierarchy for the detection package.

All exceptions inherit from DetectionError, which is the base
catch-all for the entire Phase 5 detection package.  Callers that want
coarse-grained error handling catch DetectionError; those that need to
distinguish individual failure modes catch the specific sub-class.

Hierarchy
---------
DetectionError
├── InvalidMaskError
├── ContourExtractionError
├── ContourFilterError
├── BoundingBoxError
├── ObjectPropertyError
├── DetectionConfigError
└── DetectionVisualizationError
"""


class DetectionError(Exception):
    """
    Base exception for all contour-detection failures.

    Raise this directly only when no more-specific sub-class applies.
    """


class InvalidMaskError(DetectionError):
    """
    Raised when a binary mask argument fails structural validation.

    Covers:
    - None values passed where a mask is required.
    - Non-ndarray objects.
    - Arrays with zero elements or incompatible dimensions.
    - Unsupported dtype (e.g. float32 when uint8 is required).
    """


class ContourExtractionError(DetectionError):
    """
    Raised when contour extraction cannot be completed.

    Covers:
    - OpenCV returning an unexpected result structure.
    - Retrieval or approximation mode constants that are not valid.
    """


class ContourFilterError(DetectionError):
    """
    Raised when contour filtering cannot be completed.

    Covers:
    - Invalid or malformed contour sequences.
    - Filtering configuration that is internally inconsistent.
    """


class BoundingBoxError(DetectionError):
    """
    Raised when a bounding rectangle cannot be computed.

    Covers:
    - Degenerate contours with fewer than one point.
    - OpenCV failing on ``cv2.boundingRect``.
    """


class ObjectPropertyError(DetectionError):
    """
    Raised when object property calculation fails.

    Covers:
    - Degenerate contours that produce zero-area or zero-perimeter
      values in combinations that cannot be handled safely.
    - Division-by-zero conditions that cannot be resolved.
    """


class DetectionConfigError(DetectionError):
    """
    Raised when the detection configuration contains invalid or
    logically incompatible values.

    Covers:
    - Negative minimum areas.
    - Minimum limits greater than maximum limits.
    - Aspect-ratio limits <= 0.
    - Invalid retrieval or approximation mode constants.
    - Invalid drawing thickness values.
    """


class DetectionVisualizationError(DetectionError):
    """
    Raised when annotated output cannot be produced.

    Covers:
    - Frames with unsupported channel counts.
    - Result/image dimension mismatches.
    - Failure inside the OpenCV drawing routines.
    """
