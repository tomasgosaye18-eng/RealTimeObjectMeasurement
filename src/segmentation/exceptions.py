"""
segmentation.exceptions
-----------------------
Custom exception hierarchy for the segmentation package.

All exceptions inherit from SegmentationError, which is the base
catch-all for the entire segmentation package.  Callers that want
coarse-grained error handling catch SegmentationError; those that need
to distinguish individual failure modes catch the specific sub-class.

Hierarchy
---------
SegmentationError
├── InvalidImageError
├── InvalidThresholdError
├── InvalidKernelError
├── InvalidMaskError
├── EdgeDetectionError
└── SegmentationConfigError
"""


class SegmentationError(Exception):
    """
    Base exception for all segmentation failures.

    Raise this directly only when no more-specific sub-class applies.
    """


class InvalidImageError(SegmentationError):
    """
    Raised when an image argument fails structural validation.

    Covers:
    - None values passed where an image is required.
    - Non-ndarray objects.
    - Arrays with zero elements or incompatible dimensions.
    - Unsupported dtype (e.g. float64 when uint8 is required).
    """


class InvalidThresholdError(SegmentationError):
    """
    Raised when a threshold parameter is out of its legal range.

    Covers:
    - Negative threshold values.
    - Threshold value >= maximum value.
    - Upper Canny threshold <= lower Canny threshold.
    - Block sizes that are not positive odd integers > 1.
    """


class InvalidKernelError(SegmentationError):
    """
    Raised when a morphological kernel parameter is invalid.

    Covers:
    - Non-positive kernel dimensions.
    - Even kernel sizes where odd is required.
    - Unsupported kernel shapes.
    - Invalid iteration counts.
    """


class InvalidMaskError(SegmentationError):
    """
    Raised when a binary mask fails validation.

    Covers:
    - Non-binary pixel values (not 0 or 255).
    - Incorrect dtype for a mask.
    - Dimension mismatches against a reference image.
    - Empty or all-zero masks flagged as degenerate.
    """


class EdgeDetectionError(SegmentationError):
    """
    Raised when an edge detection operation cannot be completed.

    Covers:
    - Color image passed where grayscale is strictly required and
      automatic conversion is disabled.
    - OpenCV returning unexpected output shapes or types.
    """


class SegmentationConfigError(SegmentationError):
    """
    Raised when the segmentation configuration contains invalid or
    logically incompatible values.

    Covers:
    - Block size that is not a positive odd integer > 1.
    - Kernel dimensions <= 0.
    - Canny thresholds where lower >= upper.
    - Any combination of flags that would produce an undefined pipeline.
    """
