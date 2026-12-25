"""
preprocessing.exceptions
------------------------
Custom exception hierarchy for the preprocessing module.

All exceptions inherit from PreprocessingError, which is the base
catch-all for the entire preprocessing package.  Callers that want
coarse-grained error handling catch PreprocessingError; those that need
to distinguish individual failure modes catch the specific sub-class.
"""


class PreprocessingError(Exception):
    """
    Base exception for all preprocessing failures.

    Raise this directly only when no more-specific sub-class applies.
    """


class InvalidImageError(PreprocessingError):
    """
    Raised when an image argument fails structural validation.

    Covers:
    - None values passed where an image is required.
    - Non-ndarray objects.
    - Arrays with zero elements or incompatible dimensions (not 2-D or 3-D).
    - Unsupported dtype (e.g. float64 passed to a function that requires uint8).
    """


class InvalidKernelSizeError(PreprocessingError):
    """
    Raised when a kernel size is incompatible with OpenCV requirements.

    Covers:
    - Even numbers (OpenCV requires odd kernel sizes).
    - Values less than 1.
    - Non-integer types.
    """


class InvalidParameterError(PreprocessingError):
    """
    Raised when a configuration parameter is out of its legal range.

    Covers:
    - Negative clip limits for CLAHE.
    - Non-positive tile grid dimensions.
    - Sigma values that are negative.
    - Any other domain-specific numeric constraint violation.
    """


class ColorConversionError(PreprocessingError):
    """
    Raised when a color space conversion cannot be performed.

    Covers:
    - Attempting to convert a 3-channel image to BGR when it is already BGR.
    - Attempting to run a grayscale-only operation on a multi-channel image
      without a prior conversion.
    - OpenCV returning None or an unexpected shape after conversion.
    """


class NormalizationError(PreprocessingError):
    """
    Raised when image normalization fails.

    Covers:
    - Source and destination range being identical (no-op that signals
      a likely caller mistake).
    - OpenCV normalize() returning an unexpected result.
    """


class PipelineConfigurationError(PreprocessingError):
    """
    Raised when a preprocessing pipeline is configured in an incompatible way.

    Covers:
    - Enabling both histogram equalization and CLAHE simultaneously.
    - Enabling Gaussian and median filtering simultaneously (not supported
      without an explicit override).
    - Any logical contradiction in the PreprocessingConfig values.
    """
