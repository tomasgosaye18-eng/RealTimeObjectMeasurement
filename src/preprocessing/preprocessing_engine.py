"""
preprocessing.preprocessing_engine
-------------------------------------
Central coordinator for the image preprocessing pipeline.

PreprocessingEngine owns one instance of each processing component and
routes frames through the stages that are enabled in the supplied
PreprocessingConfig.  Callers never interact with ColorConverter,
NoiseReducer, ContrastEnhancer, or ImageNormalizer directly unless they
need fine-grained control; for normal pipeline use they simply call
``process_frame``.

Pipeline execution order
------------------------
When all stages are enabled the pipeline runs in this fixed order:

    Input Frame
        │
        ▼
    Grayscale Conversion      (enable_grayscale)
        │
        ▼
    Gaussian Blur             (enable_gaussian)
      ─ OR ─
    Median Blur               (enable_median)
        │
        ▼
    Histogram Equalisation    (enable_histogram_eq)
      ─ OR ─
    CLAHE Enhancement         (enable_clahe)
        │
        ▼
    Min-Max Normalisation     (enable_normalization)
        │
        ▼
    Enhanced Output

Stage selection is driven entirely by PreprocessingConfig; no stage runs
unless its flag is True.

Performance notes
-----------------
- Component objects are created once at engine construction; they are
  reused across frames.
- The CLAHE cache inside ContrastEnhancer avoids recreating expensive
  OpenCV objects each frame.
- Timing data (per-call and rolling average) is collected with
  ``time.perf_counter`` and exposed through ``get_processing_info``.
- The input frame is never mutated; every processing step operates on a
  copy or produces a new array.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

import numpy as np

from src.preprocessing.color_converter import ColorConverter
from src.preprocessing.contrast_enhancement import ContrastEnhancer
from src.preprocessing.exceptions import InvalidImageError, PreprocessingError
from src.preprocessing.image_normalizer import ImageNormalizer
from src.preprocessing.noise_reduction import NoiseReducer
from src.preprocessing.preprocessing_config import PreprocessingConfig
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Internal image validation helper
# ---------------------------------------------------------------------------

def _validate_image(image: Optional[np.ndarray], name: str = "image") -> None:
    """Raise InvalidImageError when *image* is not a usable uint8 ndarray."""
    if image is None:
        raise InvalidImageError(f"{name} must not be None.")
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"{name} must be a numpy.ndarray, got {type(image).__name__}."
        )
    if image.size == 0:
        raise InvalidImageError(f"{name} is empty (zero elements).")
    if image.ndim not in (2, 3):
        raise InvalidImageError(
            f"{name} must be 2-D (grayscale) or 3-D (color), "
            f"got {image.ndim}-D."
        )
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"{name} must have dtype uint8, got {image.dtype}."
        )


# ---------------------------------------------------------------------------
# PreprocessingEngine
# ---------------------------------------------------------------------------

class PreprocessingEngine:
    """
    Coordinate the full image preprocessing pipeline.

    One engine instance should be created per application run and reused
    across frames.  Pass a ``PreprocessingConfig`` to customise which
    stages execute and with what parameters.

    Parameters
    ----------
    config:
        Pipeline configuration.  When omitted the default configuration
        is used: grayscale → Gaussian(5×5) → CLAHE(clip=2.0, tile=8×8).

    Attributes
    ----------
    _config : PreprocessingConfig
        Active pipeline configuration.
    _color_converter : ColorConverter
        Handles all color space conversions.
    _noise_reducer : NoiseReducer
        Applies Gaussian or median blur.
    _contrast_enhancer : ContrastEnhancer
        Applies histogram equalisation or CLAHE.
    _normalizer : ImageNormalizer
        Applies min-max normalisation.
    _frames_processed : int
        Total number of frames processed since construction (or last reset).
    _total_processing_time : float
        Cumulative processing time in seconds.
    _last_processing_time : float
        Wall-clock time of the most recent ``process_frame`` call.
    _last_stages_applied : list[str]
        Names of the stages that ran during the last ``process_frame`` call.

    Usage
    -----
        engine = PreprocessingEngine()
        result = engine.process_frame(frame)

        # Custom pipeline — grayscale + median + CLAHE
        cfg = PreprocessingConfig(
            enable_gaussian=False,
            enable_median=True,
            enable_clahe=True,
        )
        engine = PreprocessingEngine(config=cfg)
        result = engine.process_frame(frame)
    """

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self._config: PreprocessingConfig = config or PreprocessingConfig()

        # Processing components — created once, reused across frames
        self._color_converter: ColorConverter = ColorConverter()
        self._noise_reducer: NoiseReducer = NoiseReducer()
        self._contrast_enhancer: ContrastEnhancer = ContrastEnhancer()
        self._normalizer: ImageNormalizer = ImageNormalizer()

        # Performance tracking
        self._frames_processed: int = 0
        self._total_processing_time: float = 0.0
        self._last_processing_time: float = 0.0
        self._last_stages_applied: list[str] = []

        logger.info(
            "PreprocessingEngine initialised — config: %s", self._config
        )

    # ------------------------------------------------------------------
    # Primary public API
    # ------------------------------------------------------------------

    def process_frame(
        self,
        image: np.ndarray,
        config: Optional[PreprocessingConfig] = None,
    ) -> np.ndarray:
        """
        Run *image* through the configured preprocessing pipeline.

        Each stage that is enabled in the active config (or the
        per-call override *config*) is applied in the fixed order:
        grayscale → filter → contrast → normalisation.

        The original *image* array is never mutated.

        Parameters
        ----------
        image:
            Input frame.  Must be a uint8 ndarray, 2-D or 3-D.
            Typically a BGR frame from CameraManager, VideoSource, or
            ImageSource.
        config:
            Optional per-call configuration override.  If supplied, it
            replaces the engine's default config for this call only.

        Returns
        -------
        np.ndarray
            Processed image, dtype uint8.  Shape depends on which
            stages ran (grayscale conversion produces a 2-D output).

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        PreprocessingError
            If any processing stage raises an unexpected error.
        """
        _validate_image(image)

        cfg = config if config is not None else self._config
        stages_applied: list[str] = []
        t_start = time.perf_counter()

        # Always work on a copy so the caller's array is untouched
        result: np.ndarray = image.copy()

        try:
            # 1. Grayscale conversion
            if cfg.enable_grayscale and result.ndim == 3:
                result = self._color_converter.to_grayscale(result)
                stages_applied.append("grayscale")

            # 2. Noise reduction (mutually exclusive by default)
            if cfg.enable_gaussian:
                result = self._noise_reducer.gaussian_filter(
                    result,
                    kernel_size=cfg.gaussian_kernel_size,
                    sigma_x=cfg.gaussian_sigma_x,
                    sigma_y=cfg.gaussian_sigma_y,
                )
                stages_applied.append(
                    f"gaussian{cfg.gaussian_kernel_size}"
                )

            if cfg.enable_median:
                result = self._noise_reducer.median_filter(
                    result,
                    kernel_size=cfg.median_kernel_size,
                )
                stages_applied.append(f"median({cfg.median_kernel_size})")

            # 3. Contrast enhancement (mutually exclusive)
            if cfg.enable_histogram_eq:
                result = self._contrast_enhancer.histogram_equalization(result)
                stages_applied.append("hist_eq")

            elif cfg.enable_clahe:
                result = self._contrast_enhancer.apply_clahe(
                    result,
                    clip_limit=cfg.clahe_clip_limit,
                    tile_grid_size=cfg.clahe_tile_grid_size,
                )
                stages_applied.append(
                    f"clahe(clip={cfg.clahe_clip_limit},"
                    f"tile={cfg.clahe_tile_grid_size})"
                )

            # 4. Normalisation
            if cfg.enable_normalization:
                result = self._normalizer.normalize(
                    result,
                    alpha=cfg.norm_alpha,
                    beta=cfg.norm_beta,
                )
                stages_applied.append("normalize")

        except PreprocessingError:
            raise
        except Exception as exc:
            raise PreprocessingError(
                f"Unexpected error during preprocessing: {exc}"
            ) from exc

        elapsed = time.perf_counter() - t_start
        self._frames_processed += 1
        self._total_processing_time += elapsed
        self._last_processing_time = elapsed
        self._last_stages_applied = stages_applied

        logger.debug(
            "process_frame #%d: stages=%s time=%.3f ms",
            self._frames_processed,
            " → ".join(stages_applied) if stages_applied else "passthrough",
            elapsed * 1000,
        )
        return result

    # ------------------------------------------------------------------
    # Individual stage convenience methods
    # ------------------------------------------------------------------

    def convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Convert *image* to grayscale, independent of the pipeline config.

        Useful for one-off conversions without running the full pipeline.

        Parameters
        ----------
        image:
            uint8 BGR ndarray with shape ``(H, W, 3)``.

        Returns
        -------
        np.ndarray
            Grayscale image with shape ``(H, W)``, dtype uint8.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        ColorConversionError
            If the image is already grayscale.
        """
        _validate_image(image)
        return self._color_converter.to_grayscale(image)

    def apply_gaussian_filter(
        self,
        image: np.ndarray,
        config: Optional[PreprocessingConfig] = None,
    ) -> np.ndarray:
        """
        Apply Gaussian blur to *image*, independent of the pipeline config.

        Parameters
        ----------
        image:
            uint8 ndarray.
        config:
            Optional config to source kernel/sigma parameters from.
            Falls back to the engine's default config.

        Returns
        -------
        np.ndarray
            Blurred image, same shape and dtype.
        """
        _validate_image(image)
        cfg = config or self._config
        return self._noise_reducer.gaussian_filter(
            image,
            kernel_size=cfg.gaussian_kernel_size,
            sigma_x=cfg.gaussian_sigma_x,
            sigma_y=cfg.gaussian_sigma_y,
        )

    def apply_median_filter(
        self,
        image: np.ndarray,
        config: Optional[PreprocessingConfig] = None,
    ) -> np.ndarray:
        """
        Apply median blur to *image*, independent of the pipeline config.

        Parameters
        ----------
        image:
            uint8 ndarray.
        config:
            Optional config to source kernel size from.
            Falls back to the engine's default config.

        Returns
        -------
        np.ndarray
            Denoised image, same shape and dtype.
        """
        _validate_image(image)
        cfg = config or self._config
        return self._noise_reducer.median_filter(
            image,
            kernel_size=cfg.median_kernel_size,
        )

    def enhance_histogram(self, image: np.ndarray) -> np.ndarray:
        """
        Apply global histogram equalisation to *image*.

        Parameters
        ----------
        image:
            uint8 ndarray, grayscale or BGR.

        Returns
        -------
        np.ndarray
            Equalised 2-D grayscale image, dtype uint8.
        """
        _validate_image(image)
        return self._contrast_enhancer.histogram_equalization(image)

    def enhance_clahe(
        self,
        image: np.ndarray,
        config: Optional[PreprocessingConfig] = None,
    ) -> np.ndarray:
        """
        Apply CLAHE to *image*, independent of the pipeline config.

        Parameters
        ----------
        image:
            uint8 ndarray, grayscale or BGR.
        config:
            Optional config to source clip limit and tile grid from.
            Falls back to the engine's default config.

        Returns
        -------
        np.ndarray
            CLAHE-enhanced image, same shape as input, dtype uint8.
        """
        _validate_image(image)
        cfg = config or self._config
        return self._contrast_enhancer.apply_clahe(
            image,
            clip_limit=cfg.clahe_clip_limit,
            tile_grid_size=cfg.clahe_tile_grid_size,
        )

    # ------------------------------------------------------------------
    # Configuration management
    # ------------------------------------------------------------------

    @property
    def config(self) -> PreprocessingConfig:
        """Return the engine's active default configuration."""
        return self._config

    def update_config(self, config: PreprocessingConfig) -> None:
        """
        Replace the engine's default configuration.

        Parameters
        ----------
        config:
            A validated PreprocessingConfig.  The CLAHE cache is
            preserved; it will grow automatically if new clip/tile
            combinations are requested.
        """
        self._config = config
        logger.info("PreprocessingEngine config updated: %s", config)

    # ------------------------------------------------------------------
    # Statistics and diagnostics
    # ------------------------------------------------------------------

    def get_processing_info(self) -> Dict[str, Any]:
        """
        Return runtime statistics for the engine.

        Returns
        -------
        dict
            Keys:

            ``frames_processed``
                Total number of ``process_frame`` calls since
                construction or the last ``reset_stats`` call.
            ``total_processing_time_ms``
                Cumulative wall-clock time in milliseconds.
            ``average_processing_time_ms``
                Mean time per frame in milliseconds, or ``0.0`` if
                no frames have been processed.
            ``last_processing_time_ms``
                Time taken by the most recent call in milliseconds.
            ``last_stages_applied``
                Ordered list of stage names from the most recent call.
            ``config``
                The active PreprocessingConfig as a plain dict.
        """
        avg = (
            (self._total_processing_time / self._frames_processed) * 1000
            if self._frames_processed > 0
            else 0.0
        )
        return {
            "frames_processed": self._frames_processed,
            "total_processing_time_ms": round(
                self._total_processing_time * 1000, 3
            ),
            "average_processing_time_ms": round(avg, 3),
            "last_processing_time_ms": round(
                self._last_processing_time * 1000, 3
            ),
            "last_stages_applied": list(self._last_stages_applied),
            "config": self._config.as_dict(),
        }

    def reset_stats(self) -> None:
        """
        Reset performance counters.

        Does not affect the pipeline configuration or processing
        component state.
        """
        self._frames_processed = 0
        self._total_processing_time = 0.0
        self._last_processing_time = 0.0
        self._last_stages_applied = []
        logger.debug("PreprocessingEngine: performance stats reset.")

    def __repr__(self) -> str:
        return (
            f"PreprocessingEngine("
            f"frames_processed={self._frames_processed}, "
            f"config={self._config!r})"
        )
