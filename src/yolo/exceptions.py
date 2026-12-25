"""
yolo.exceptions
---------------
Exception hierarchy for the YOLO deep learning integration module.

All exceptions inherit from YOLOError, allowing callers to catch all
Phase 8 errors with a single except clause.

Exception Hierarchy
-------------------
YOLOError
├── ModelLoadError
├── InferenceError
├── InvalidInputError
├── DeviceError
└── ConfigurationError

Usage
-----
    from src.yolo import YOLODetector, YOLOError, ModelLoadError

    try:
        detector = YOLODetector()
        result = detector.detect(image)
    except ModelLoadError as e:
        print(f"Model loading failed: {e}")
    except YOLOError as e:
        print(f"YOLO error: {e}")
"""


class YOLOError(Exception):
    """
    Base exception for all YOLO module errors.

    Catch this to handle any error from Phase 8 without needing to
    enumerate all specific exception types.
    """
    pass


class ModelLoadError(YOLOError):
    """
    Raised when a YOLO model cannot be loaded or initialized.

    Causes
    ------
    - Model file does not exist at the specified path.
    - Model file is corrupted or in an unsupported format.
    - Ultralytics framework is not installed.
    - Model architecture is incompatible.
    """
    pass


class InferenceError(YOLOError):
    """
    Raised when model inference fails.

    Causes
    ------
    - Input image has invalid shape or dtype.
    - GPU out-of-memory error during inference.
    - Model produces invalid or unexpected output.
    - Framework-level inference failure.
    """
    pass


class InvalidInputError(YOLOError):
    """
    Raised when input validation fails before inference.

    Causes
    ------
    - Input is None, not a NumPy array, or has wrong dtype.
    - Image has zero dimensions or invalid shape.
    - Image channels are incompatible (not 1 or 3).
    """
    pass


class DeviceError(YOLOError):
    """
    Raised when device selection or initialization fails.

    Causes
    ------
    - Requested GPU device but CUDA is unavailable.
    - Invalid device identifier.
    - Device initialization error.
    """
    pass


class ConfigurationError(YOLOError):
    """
    Raised when YOLO configuration is invalid.

    Causes
    ------
    - Confidence threshold out of valid range [0.0, 1.0].
    - IoU threshold out of valid range [0.0, 1.0].
    - Invalid image size or batch size.
    - Incompatible configuration parameters.
    """
    pass
