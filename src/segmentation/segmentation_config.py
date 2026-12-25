"""
segmentation.segmentation_config
----------------------------------
Centralised, validated configuration for the segmentation pipeline.

SegmentationConfig holds every tuneable parameter for the segmentation
engine and enforces domain constraints at construction time.  No
segmentation module should embed magic numbers; all defaults and limits
live here.

Configuration groups
--------------------
- Thresholding : binary, adaptive mean, adaptive Gaussian, Otsu.
- Canny        : lower/upper thresholds, aperture, L2 gradient.
- Morphology   : kernel shape/size, iteration counts, opening/closing flags.

Usage
-----
    from src.segmentation.segmentation_config import SegmentationConfig

    # Default configuration
    cfg = SegmentationConfig()

    # Custom configuration — Otsu + aggressive morphological cleanup
    cfg = SegmentationConfig(
        enable_otsu=True,
        enable_binary=False,
        morph_kernel_width=7,
        morph_kernel_height=7,
        morph_iterations=3,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import cv2

from src.segmentation.exceptions import (
    InvalidThresholdError,
    InvalidKernelError,
    SegmentationConfigError,
)


# ---------------------------------------------------------------------------
# Module-level defaults — single source of truth for all segmentation magic
# numbers throughout the package.
# ---------------------------------------------------------------------------

# --- Binary thresholding --------------------------------------------------
DEFAULT_THRESHOLD_VALUE: int = 127
DEFAULT_THRESHOLD_MAX_VALUE: int = 255
DEFAULT_THRESHOLD_TYPE: int = cv2.THRESH_BINARY

# --- Adaptive thresholding ------------------------------------------------
DEFAULT_ADAPTIVE_MAX_VALUE: int = 255
DEFAULT_ADAPTIVE_METHOD: int = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
DEFAULT_ADAPTIVE_THRESHOLD_TYPE: int = cv2.THRESH_BINARY
DEFAULT_ADAPTIVE_BLOCK_SIZE: int = 11
DEFAULT_ADAPTIVE_C: float = 2.0

# --- Canny edge detection -------------------------------------------------
DEFAULT_CANNY_LOWER: int = 50
DEFAULT_CANNY_UPPER: int = 150
DEFAULT_CANNY_APERTURE: int = 3
DEFAULT_CANNY_L2_GRADIENT: bool = False

# --- Morphological operations ---------------------------------------------
DEFAULT_MORPH_KERNEL_WIDTH: int = 5
DEFAULT_MORPH_KERNEL_HEIGHT: int = 5
DEFAULT_MORPH_KERNEL_SHAPE: int = cv2.MORPH_RECT   # rectangle
DEFAULT_MORPH_ITERATIONS: int = 1

# Valid kernel shape constants (for validation)
VALID_KERNEL_SHAPES: Tuple[int, ...] = (
    cv2.MORPH_RECT,
    cv2.MORPH_ELLIPSE,
    cv2.MORPH_CROSS,
)

# Valid threshold types for binary thresholding
VALID_THRESHOLD_TYPES: Tuple[int, ...] = (
    cv2.THRESH_BINARY,
    cv2.THRESH_BINARY_INV,
    cv2.THRESH_TRUNC,
    cv2.THRESH_TOZERO,
    cv2.THRESH_TOZERO_INV,
)

# Valid adaptive methods
VALID_ADAPTIVE_METHODS: Tuple[int, ...] = (
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
)

# Valid adaptive threshold types
VALID_ADAPTIVE_THRESHOLD_TYPES: Tuple[int, ...] = (
    cv2.THRESH_BINARY,
    cv2.THRESH_BINARY_INV,
)

# Canny aperture sizes (must be 3, 5, or 7 per OpenCV requirements)
VALID_CANNY_APERTURES: Tuple[int, ...] = (3, 5, 7)

# ---------------------------------------------------------------------------
# Helper: block size validation for adaptive thresholding
# ---------------------------------------------------------------------------

def _validate_block_size(size: int, name: str = "block_size") -> None:
    """
    Raise InvalidThresholdError when *size* is not valid for adaptive
    thresholding.

    OpenCV adaptive thresholding requires the block size to be:
    - A positive integer.
    - An odd number.
    - Greater than 1.

    Parameters
    ----------
    size:
        The block size to validate.
    name:
        Human-readable parameter name used in the error message.

    Raises
    ------
    InvalidThresholdError
        If *size* fails any of the above conditions.
    """
    if not isinstance(size, int):
        raise InvalidThresholdError(
            f"{name} must be an integer, got {type(size).__name__}."
        )
    if size <= 1:
        raise InvalidThresholdError(
            f"{name} must be > 1, got {size}."
        )
    if size % 2 == 0:
        raise InvalidThresholdError(
            f"{name} must be an odd integer (OpenCV requirement), got {size}."
        )


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class SegmentationConfig:
    """
    Validated configuration for a segmentation pipeline run.

    Each ``enable_*`` flag independently activates a technique.
    Multiple techniques can be enabled simultaneously; the
    SegmentationEngine runs the ones that are requested.

    Parameters
    ----------
    Thresholding flags
    ------------------
    enable_binary : bool
        Enable binary thresholding with a fixed threshold value.
        Default: ``True``.
    enable_adaptive : bool
        Enable adaptive (mean or Gaussian) thresholding.
        Default: ``True``.
    enable_otsu : bool
        Enable Otsu automatic thresholding.
        Default: ``True``.

    Binary thresholding parameters
    -------------------------------
    threshold_value : int
        Fixed threshold value [0, 255] for binary thresholding.
        Default: ``127``.
    threshold_max_value : int
        Maximum pixel value assigned to thresholded pixels.
        Default: ``255``.
    threshold_type : int
        OpenCV threshold type constant (THRESH_BINARY,
        THRESH_BINARY_INV, THRESH_TRUNC, THRESH_TOZERO,
        THRESH_TOZERO_INV).  Default: ``cv2.THRESH_BINARY``.

    Adaptive thresholding parameters
    ----------------------------------
    adaptive_max_value : int
        Maximum pixel value for adaptive threshold output.
        Default: ``255``.
    adaptive_method : int
        ``cv2.ADAPTIVE_THRESH_MEAN_C`` or
        ``cv2.ADAPTIVE_THRESH_GAUSSIAN_C``.
        Default: ``cv2.ADAPTIVE_THRESH_GAUSSIAN_C``.
    adaptive_threshold_type : int
        Output type: ``cv2.THRESH_BINARY`` or
        ``cv2.THRESH_BINARY_INV``.  Default: ``cv2.THRESH_BINARY``.
    adaptive_block_size : int
        Neighbourhood size (pixels).  Must be a positive odd integer
        > 1.  Default: ``11``.
    adaptive_c : float
        Constant subtracted from the weighted mean.
        Default: ``2.0``.

    Canny parameters
    ----------------
    canny_lower : int
        Lower hysteresis threshold for Canny edge detection.
        Default: ``50``.
    canny_upper : int
        Upper hysteresis threshold.  Must be > ``canny_lower``.
        Default: ``150``.
    canny_aperture : int
        Sobel aperture size: 3, 5, or 7.  Default: ``3``.
    canny_l2_gradient : bool
        Use L2 norm for gradient magnitude; False → L1 (faster).
        Default: ``False``.

    Morphology parameters
    ---------------------
    morph_kernel_width : int
        Structuring element width in pixels.  Must be >= 1.
        Default: ``5``.
    morph_kernel_height : int
        Structuring element height in pixels.  Must be >= 1.
        Default: ``5``.
    morph_kernel_shape : int
        Kernel shape constant: ``cv2.MORPH_RECT``,
        ``cv2.MORPH_ELLIPSE``, or ``cv2.MORPH_CROSS``.
        Default: ``cv2.MORPH_RECT``.
    morph_iterations : int
        Number of times to apply each morphological operation.
        Must be >= 1.  Default: ``1``.
    enable_opening : bool
        Enable morphological opening (erosion then dilation) to
        remove small foreground noise.  Default: ``True``.
    enable_closing : bool
        Enable morphological closing (dilation then erosion) to
        fill small holes.  Default: ``True``.
    """

    # --- Thresholding enable flags ----------------------------------------
    enable_binary: bool = True
    enable_adaptive: bool = True
    enable_otsu: bool = True

    # --- Binary thresholding parameters -----------------------------------
    threshold_value: int = DEFAULT_THRESHOLD_VALUE
    threshold_max_value: int = DEFAULT_THRESHOLD_MAX_VALUE
    threshold_type: int = field(default_factory=lambda: DEFAULT_THRESHOLD_TYPE)

    # --- Adaptive thresholding parameters ---------------------------------
    adaptive_max_value: int = DEFAULT_ADAPTIVE_MAX_VALUE
    adaptive_method: int = field(default_factory=lambda: DEFAULT_ADAPTIVE_METHOD)
    adaptive_threshold_type: int = field(
        default_factory=lambda: DEFAULT_ADAPTIVE_THRESHOLD_TYPE
    )
    adaptive_block_size: int = DEFAULT_ADAPTIVE_BLOCK_SIZE
    adaptive_c: float = DEFAULT_ADAPTIVE_C

    # --- Canny parameters -------------------------------------------------
    canny_lower: int = DEFAULT_CANNY_LOWER
    canny_upper: int = DEFAULT_CANNY_UPPER
    canny_aperture: int = DEFAULT_CANNY_APERTURE
    canny_l2_gradient: bool = DEFAULT_CANNY_L2_GRADIENT

    # --- Morphology parameters --------------------------------------------
    morph_kernel_width: int = DEFAULT_MORPH_KERNEL_WIDTH
    morph_kernel_height: int = DEFAULT_MORPH_KERNEL_HEIGHT
    morph_kernel_shape: int = field(
        default_factory=lambda: DEFAULT_MORPH_KERNEL_SHAPE
    )
    morph_iterations: int = DEFAULT_MORPH_ITERATIONS
    enable_opening: bool = True
    enable_closing: bool = True

    # ------------------------------------------------------------------
    # Post-init validation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        """Validate all fields immediately after construction."""
        self._validate_threshold_params()
        self._validate_adaptive_params()
        self._validate_canny_params()
        self._validate_morph_params()

    # ------------------------------------------------------------------
    # Private validators
    # ------------------------------------------------------------------

    def _validate_threshold_params(self) -> None:
        """Validate binary thresholding parameters."""
        if not (0 <= self.threshold_value <= 255):
            raise InvalidThresholdError(
                f"threshold_value must be in [0, 255], got {self.threshold_value}."
            )
        if not (1 <= self.threshold_max_value <= 255):
            raise InvalidThresholdError(
                f"threshold_max_value must be in [1, 255], "
                f"got {self.threshold_max_value}."
            )
        if self.threshold_type not in VALID_THRESHOLD_TYPES:
            raise InvalidThresholdError(
                f"threshold_type {self.threshold_type} is not a valid OpenCV "
                f"threshold type constant.  Valid values: {VALID_THRESHOLD_TYPES}."
            )

    def _validate_adaptive_params(self) -> None:
        """Validate adaptive thresholding parameters."""
        if not (1 <= self.adaptive_max_value <= 255):
            raise InvalidThresholdError(
                f"adaptive_max_value must be in [1, 255], "
                f"got {self.adaptive_max_value}."
            )
        if self.adaptive_method not in VALID_ADAPTIVE_METHODS:
            raise InvalidThresholdError(
                f"adaptive_method {self.adaptive_method} is not a valid OpenCV "
                f"adaptive method constant.  Valid: {VALID_ADAPTIVE_METHODS}."
            )
        if self.adaptive_threshold_type not in VALID_ADAPTIVE_THRESHOLD_TYPES:
            raise InvalidThresholdError(
                f"adaptive_threshold_type {self.adaptive_threshold_type} must be "
                f"THRESH_BINARY or THRESH_BINARY_INV."
            )
        _validate_block_size(self.adaptive_block_size, "adaptive_block_size")

    def _validate_canny_params(self) -> None:
        """Validate Canny edge detection parameters."""
        if self.canny_lower < 0:
            raise InvalidThresholdError(
                f"canny_lower must be >= 0, got {self.canny_lower}."
            )
        if self.canny_upper <= self.canny_lower:
            raise InvalidThresholdError(
                f"canny_upper ({self.canny_upper}) must be strictly greater than "
                f"canny_lower ({self.canny_lower})."
            )
        if self.canny_aperture not in VALID_CANNY_APERTURES:
            raise SegmentationConfigError(
                f"canny_aperture must be 3, 5, or 7, got {self.canny_aperture}."
            )

    def _validate_morph_params(self) -> None:
        """Validate morphological operation parameters."""
        if self.morph_kernel_width < 1:
            raise InvalidKernelError(
                f"morph_kernel_width must be >= 1, got {self.morph_kernel_width}."
            )
        if self.morph_kernel_height < 1:
            raise InvalidKernelError(
                f"morph_kernel_height must be >= 1, got {self.morph_kernel_height}."
            )
        if self.morph_kernel_shape not in VALID_KERNEL_SHAPES:
            raise InvalidKernelError(
                f"morph_kernel_shape {self.morph_kernel_shape} is not a valid "
                f"OpenCV structuring element shape constant.  "
                f"Valid: MORPH_RECT={cv2.MORPH_RECT}, "
                f"MORPH_ELLIPSE={cv2.MORPH_ELLIPSE}, "
                f"MORPH_CROSS={cv2.MORPH_CROSS}."
            )
        if self.morph_iterations < 1:
            raise InvalidKernelError(
                f"morph_iterations must be >= 1, got {self.morph_iterations}."
            )

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def as_dict(self) -> dict:
        """Return all configuration fields as a plain dictionary."""
        return {
            # Thresholding flags
            "enable_binary": self.enable_binary,
            "enable_adaptive": self.enable_adaptive,
            "enable_otsu": self.enable_otsu,
            # Binary parameters
            "threshold_value": self.threshold_value,
            "threshold_max_value": self.threshold_max_value,
            "threshold_type": self.threshold_type,
            # Adaptive parameters
            "adaptive_max_value": self.adaptive_max_value,
            "adaptive_method": self.adaptive_method,
            "adaptive_threshold_type": self.adaptive_threshold_type,
            "adaptive_block_size": self.adaptive_block_size,
            "adaptive_c": self.adaptive_c,
            # Canny parameters
            "canny_lower": self.canny_lower,
            "canny_upper": self.canny_upper,
            "canny_aperture": self.canny_aperture,
            "canny_l2_gradient": self.canny_l2_gradient,
            # Morphology parameters
            "morph_kernel_width": self.morph_kernel_width,
            "morph_kernel_height": self.morph_kernel_height,
            "morph_kernel_shape": self.morph_kernel_shape,
            "morph_iterations": self.morph_iterations,
            "enable_opening": self.enable_opening,
            "enable_closing": self.enable_closing,
        }

    def __repr__(self) -> str:
        active: list[str] = []
        if self.enable_binary:
            active.append(f"binary(thresh={self.threshold_value})")
        if self.enable_adaptive:
            active.append(
                f"adaptive(block={self.adaptive_block_size},"
                f"C={self.adaptive_c})"
            )
        if self.enable_otsu:
            active.append("otsu")
        active.append(
            f"canny({self.canny_lower},{self.canny_upper})"
        )
        if self.enable_opening:
            active.append("opening")
        if self.enable_closing:
            active.append("closing")
        return f"SegmentationConfig(pipeline=[{' → '.join(active)}])"
