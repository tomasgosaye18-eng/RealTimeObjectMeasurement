"""
preprocessing.preprocessing_config
-----------------------------------
Centralised, validated configuration for the preprocessing pipeline.

PreprocessingConfig holds every tuneable parameter for the preprocessing
engine and enforces domain constraints at construction time.  No
preprocessing module should embed magic numbers; all defaults and
limits live here.

Usage
-----
    from src.preprocessing.preprocessing_config import PreprocessingConfig

    # Default pipeline: grayscale → Gaussian → CLAHE
    cfg = PreprocessingConfig()

    # Custom pipeline
    cfg = PreprocessingConfig(
        enable_grayscale=True,
        enable_gaussian=False,
        enable_median=True,
        median_kernel_size=7,
        enable_histogram_eq=False,
        enable_clahe=True,
        clahe_clip_limit=3.0,
        clahe_tile_grid_size=(16, 16),
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from src.preprocessing.exceptions import (
    InvalidKernelSizeError,
    InvalidParameterError,
    PipelineConfigurationError,
)


# ---------------------------------------------------------------------------
# Module-level defaults (single source of truth for all preprocessing magic
# numbers throughout the package).
# ---------------------------------------------------------------------------

# --- Gaussian filtering ---------------------------------------------------
DEFAULT_GAUSSIAN_KERNEL_SIZE: Tuple[int, int] = (5, 5)
DEFAULT_GAUSSIAN_SIGMA_X: float = 0.0   # 0 → OpenCV computes from kernel
DEFAULT_GAUSSIAN_SIGMA_Y: float = 0.0

# --- Median filtering -----------------------------------------------------
DEFAULT_MEDIAN_KERNEL_SIZE: int = 5

# --- CLAHE ----------------------------------------------------------------
DEFAULT_CLAHE_CLIP_LIMIT: float = 2.0
DEFAULT_CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)

# --- Normalisation --------------------------------------------------------
DEFAULT_NORM_ALPHA: float = 0.0    # min of output range
DEFAULT_NORM_BETA: float = 255.0   # max of output range

# --- Kernel size limits ---------------------------------------------------
MIN_KERNEL_SIZE: int = 1
MAX_KERNEL_SIZE: int = 31   # practical cap; OpenCV supports larger but
                             # very large kernels are rarely useful here


# ---------------------------------------------------------------------------
# Helper: kernel size validation (shared by multiple modules)
# ---------------------------------------------------------------------------

def validate_kernel_size(size: int, name: str = "kernel_size") -> None:
    """
    Raise InvalidKernelSizeError when *size* is not a valid OpenCV kernel size.

    OpenCV requires kernel sizes to be:
    - Positive integers.
    - Odd numbers.

    Parameters
    ----------
    size:
        The kernel size to validate.
    name:
        Human-readable parameter name used in the error message.

    Raises
    ------
    InvalidKernelSizeError
        If *size* fails any of the above conditions.
    """
    if not isinstance(size, int):
        raise InvalidKernelSizeError(
            f"{name} must be an integer, got {type(size).__name__}."
        )
    if size < MIN_KERNEL_SIZE:
        raise InvalidKernelSizeError(
            f"{name} must be >= {MIN_KERNEL_SIZE}, got {size}."
        )
    if size % 2 == 0:
        raise InvalidKernelSizeError(
            f"{name} must be odd (OpenCV requirement), got {size}."
        )
    if size > MAX_KERNEL_SIZE:
        raise InvalidKernelSizeError(
            f"{name} must be <= {MAX_KERNEL_SIZE}, got {size}."
        )


def validate_kernel_tuple(
    kernel: Tuple[int, int], name: str = "kernel_size"
) -> None:
    """
    Validate a 2-tuple kernel size ``(width, height)`` for functions like
    ``cv2.GaussianBlur`` that accept a tuple.

    Parameters
    ----------
    kernel:
        ``(width, height)`` tuple where both values must pass
        :func:`validate_kernel_size`.
    name:
        Human-readable parameter name used in error messages.

    Raises
    ------
    InvalidKernelSizeError
        If the tuple has wrong length or either component is invalid.
    """
    if not (isinstance(kernel, (tuple, list)) and len(kernel) == 2):
        raise InvalidKernelSizeError(
            f"{name} must be a 2-tuple (width, height), got {kernel!r}."
        )
    validate_kernel_size(int(kernel[0]), f"{name}[0] (width)")
    validate_kernel_size(int(kernel[1]), f"{name}[1] (height)")


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class PreprocessingConfig:
    """
    Validated configuration for a preprocessing pipeline run.

    Each boolean ``enable_*`` flag toggles the corresponding processing
    stage.  Numeric fields control the parameters of that stage.

    Attributes
    ----------
    enable_grayscale : bool
        Convert the input frame to grayscale before further processing.
        Default: ``True``.
    enable_gaussian : bool
        Apply Gaussian blur.  Mutually exclusive with ``enable_median``
        (you may set both to False but not both to True without
        explicitly setting ``allow_dual_filter=True``).
        Default: ``True``.
    enable_median : bool
        Apply median blur.  See ``enable_gaussian`` for exclusion note.
        Default: ``False``.
    allow_dual_filter : bool
        Override the mutual-exclusion guard and permit both Gaussian
        and median filters to run in sequence.  Intended for advanced
        pipelines only.  Default: ``False``.
    enable_histogram_eq : bool
        Apply global histogram equalisation.  Mutually exclusive with
        ``enable_clahe``.  Default: ``False``.
    enable_clahe : bool
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalisation).
        Mutually exclusive with ``enable_histogram_eq``.
        Default: ``True``.
    enable_normalization : bool
        Apply min-max normalisation as the final step.
        Default: ``False``.
    gaussian_kernel_size : tuple[int, int]
        ``(width, height)`` kernel for Gaussian blur.
        Both values must be odd and positive.
        Default: ``(5, 5)``.
    gaussian_sigma_x : float
        Sigma in the X direction for Gaussian blur.
        ``0.0`` lets OpenCV compute it from the kernel size.
        Default: ``0.0``.
    gaussian_sigma_y : float
        Sigma in the Y direction.  ``0.0`` copies ``sigma_x``.
        Default: ``0.0``.
    median_kernel_size : int
        Aperture size for median blur.  Must be odd and >= 1.
        Default: ``5``.
    clahe_clip_limit : float
        Threshold for contrast limiting in CLAHE.  Must be > 0.
        Default: ``2.0``.
    clahe_tile_grid_size : tuple[int, int]
        ``(width, height)`` of the CLAHE tile grid.
        Both values must be >= 1.  Default: ``(8, 8)``.
    norm_alpha : float
        Lower bound of the normalised pixel range.  Default: ``0.0``.
    norm_beta : float
        Upper bound of the normalised pixel range.  Must be > ``norm_alpha``.
        Default: ``255.0``.
    """

    # --- Pipeline toggles -------------------------------------------------
    enable_grayscale: bool = True
    enable_gaussian: bool = True
    enable_median: bool = False
    allow_dual_filter: bool = False
    enable_histogram_eq: bool = False
    enable_clahe: bool = True
    enable_normalization: bool = False

    # --- Gaussian parameters ----------------------------------------------
    gaussian_kernel_size: Tuple[int, int] = field(
        default_factory=lambda: DEFAULT_GAUSSIAN_KERNEL_SIZE
    )
    gaussian_sigma_x: float = DEFAULT_GAUSSIAN_SIGMA_X
    gaussian_sigma_y: float = DEFAULT_GAUSSIAN_SIGMA_Y

    # --- Median parameters ------------------------------------------------
    median_kernel_size: int = DEFAULT_MEDIAN_KERNEL_SIZE

    # --- CLAHE parameters -------------------------------------------------
    clahe_clip_limit: float = DEFAULT_CLAHE_CLIP_LIMIT
    clahe_tile_grid_size: Tuple[int, int] = field(
        default_factory=lambda: DEFAULT_CLAHE_TILE_GRID_SIZE
    )

    # --- Normalisation parameters -----------------------------------------
    norm_alpha: float = DEFAULT_NORM_ALPHA
    norm_beta: float = DEFAULT_NORM_BETA

    # ------------------------------------------------------------------
    # Post-init validation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        """Validate all fields immediately after construction."""
        self._validate_filter_exclusion()
        self._validate_enhancement_exclusion()
        self._validate_gaussian_params()
        self._validate_median_params()
        self._validate_clahe_params()
        self._validate_norm_params()

    # ------------------------------------------------------------------
    # Private validators
    # ------------------------------------------------------------------

    def _validate_filter_exclusion(self) -> None:
        """Gaussian and median filters are mutually exclusive by default."""
        if self.enable_gaussian and self.enable_median and not self.allow_dual_filter:
            raise PipelineConfigurationError(
                "enable_gaussian and enable_median cannot both be True unless "
                "allow_dual_filter=True is set explicitly."
            )

    def _validate_enhancement_exclusion(self) -> None:
        """Histogram equalisation and CLAHE are mutually exclusive."""
        if self.enable_histogram_eq and self.enable_clahe:
            raise PipelineConfigurationError(
                "enable_histogram_eq and enable_clahe cannot both be True. "
                "Choose one contrast enhancement method."
            )

    def _validate_gaussian_params(self) -> None:
        """Validate Gaussian kernel size and sigma values."""
        validate_kernel_tuple(self.gaussian_kernel_size, "gaussian_kernel_size")
        if self.gaussian_sigma_x < 0:
            raise InvalidParameterError(
                f"gaussian_sigma_x must be >= 0, got {self.gaussian_sigma_x}."
            )
        if self.gaussian_sigma_y < 0:
            raise InvalidParameterError(
                f"gaussian_sigma_y must be >= 0, got {self.gaussian_sigma_y}."
            )

    def _validate_median_params(self) -> None:
        """Validate median kernel size."""
        validate_kernel_size(self.median_kernel_size, "median_kernel_size")

    def _validate_clahe_params(self) -> None:
        """Validate CLAHE clip limit and tile grid size."""
        if self.clahe_clip_limit <= 0:
            raise InvalidParameterError(
                f"clahe_clip_limit must be > 0, got {self.clahe_clip_limit}."
            )
        tg = self.clahe_tile_grid_size
        if not (isinstance(tg, (tuple, list)) and len(tg) == 2):
            raise InvalidParameterError(
                f"clahe_tile_grid_size must be a 2-tuple, got {tg!r}."
            )
        if tg[0] < 1 or tg[1] < 1:
            raise InvalidParameterError(
                f"clahe_tile_grid_size values must be >= 1, got {tg}."
            )

    def _validate_norm_params(self) -> None:
        """Validate normalisation alpha/beta range."""
        if self.norm_alpha >= self.norm_beta:
            raise InvalidParameterError(
                f"norm_alpha ({self.norm_alpha}) must be strictly less than "
                f"norm_beta ({self.norm_beta})."
            )

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def as_dict(self) -> dict:
        """Return all configuration fields as a plain dictionary."""
        return {
            "enable_grayscale": self.enable_grayscale,
            "enable_gaussian": self.enable_gaussian,
            "enable_median": self.enable_median,
            "allow_dual_filter": self.allow_dual_filter,
            "enable_histogram_eq": self.enable_histogram_eq,
            "enable_clahe": self.enable_clahe,
            "enable_normalization": self.enable_normalization,
            "gaussian_kernel_size": self.gaussian_kernel_size,
            "gaussian_sigma_x": self.gaussian_sigma_x,
            "gaussian_sigma_y": self.gaussian_sigma_y,
            "median_kernel_size": self.median_kernel_size,
            "clahe_clip_limit": self.clahe_clip_limit,
            "clahe_tile_grid_size": self.clahe_tile_grid_size,
            "norm_alpha": self.norm_alpha,
            "norm_beta": self.norm_beta,
        }

    def __repr__(self) -> str:
        active = []
        if self.enable_grayscale:
            active.append("grayscale")
        if self.enable_gaussian:
            active.append(f"gaussian{self.gaussian_kernel_size}")
        if self.enable_median:
            active.append(f"median({self.median_kernel_size})")
        if self.enable_histogram_eq:
            active.append("hist_eq")
        if self.enable_clahe:
            active.append(f"clahe(clip={self.clahe_clip_limit})")
        if self.enable_normalization:
            active.append("normalize")
        pipeline_str = " → ".join(active) if active else "passthrough"
        return f"PreprocessingConfig(pipeline=[{pipeline_str}])"
