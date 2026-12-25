"""
segmentation.segmentation_engine
----------------------------------
Central coordinator for the image segmentation and edge detection pipeline.

SegmentationEngine owns one instance of each processing component and
routes frames through the stages that are requested via SegmentationConfig.
Callers never interact with ThresholdingProcessor, EdgeDetector,
MorphologicalProcessor, or MaskProcessor directly for normal pipeline use;
they simply call ``segment_image`` or the individual stage methods.

Supported workflows
-------------------
Two workflows operate **independently** and can be run together or apart:

Binary mask workflow
    Enhanced grayscale image
        │
        ▼
    Binary / Adaptive / Otsu Thresholding
        │
        ▼
    Morphological Opening          (if config.enable_opening)
        │
        ▼
    Morphological Closing          (if config.enable_closing)
        │
        ▼
    Clean Binary Mask

Edge detection workflow
    Enhanced grayscale image
        │
        ▼
    Canny Edge Detection
        │
        ▼
    Edge Map

``segment_image`` runs both workflows and returns a ``SegmentationResult``
dataclass that bundles all outputs together.

Phase 3 integration
-------------------
Frames from ``PreprocessingEngine.process_frame()`` are accepted directly:

    from src.preprocessing import PreprocessingEngine
    from src.segmentation  import SegmentationEngine

    pre_engine = PreprocessingEngine()
    seg_engine = SegmentationEngine()

    enhanced = pre_engine.process_frame(bgr_frame)   # → 2-D uint8
    result   = seg_engine.segment_image(enhanced)
    mask     = result.binary_mask
    edges    = result.edge_map

Performance notes
-----------------
- Component objects are created once at engine construction; they are
  reused across frames.
- The morphological kernel cache in MorphologicalProcessor avoids
  rebuilding structuring elements per frame.
- Timing data (per-call and rolling average) is collected with
  ``time.perf_counter`` and exposed through ``get_segmentation_info``.
- The input frame is never mutated; every processing step copies or
  produces a new array.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.segmentation.edge_detector import EdgeDetector
from src.segmentation.exceptions import InvalidImageError, SegmentationError
from src.segmentation.mask_processor import MaskProcessor
from src.segmentation.morphological_operations import MorphologicalProcessor
from src.segmentation.segmentation_config import SegmentationConfig
from src.segmentation.thresholding import ThresholdingProcessor
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class SegmentationResult:
    """
    Container returned by ``SegmentationEngine.segment_image``.

    Attributes
    ----------
    original : np.ndarray
        Unmodified copy of the input image passed to ``segment_image``.
    binary_mask : np.ndarray or None
        Clean binary mask produced by the thresholding + morphology
        workflow.  ``None`` if no thresholding method was enabled.
    edge_map : np.ndarray or None
        Binary edge map produced by Canny detection.  ``None`` if Canny
        was not run.
    binary_threshold : np.ndarray or None
        Raw binary threshold output (before morphology).
    adaptive_mean_threshold : np.ndarray or None
        Raw adaptive-mean threshold output.
    adaptive_gaussian_threshold : np.ndarray or None
        Raw adaptive-Gaussian threshold output.
    otsu_threshold : np.ndarray or None
        Raw Otsu threshold output.
    otsu_value : float
        Threshold value calculated by Otsu's algorithm (0.0 if not run).
    opened_mask : np.ndarray or None
        Mask after morphological opening (before closing).
    closed_mask : np.ndarray or None
        Mask after morphological closing (= ``binary_mask`` when both
        opening and closing are enabled).
    mask_statistics : dict
        Pixel-level statistics for ``binary_mask`` (see
        ``MaskProcessor.get_mask_statistics``).  Empty dict when no
        mask was produced.
    stages_applied : list[str]
        Ordered list of stage names executed during this call.
    processing_time_ms : float
        Wall-clock time for this call in milliseconds.
    """

    original: np.ndarray = field(repr=False)
    binary_mask: Optional[np.ndarray] = field(default=None, repr=False)
    edge_map: Optional[np.ndarray] = field(default=None, repr=False)

    # Individual thresholding outputs
    binary_threshold: Optional[np.ndarray] = field(default=None, repr=False)
    adaptive_mean_threshold: Optional[np.ndarray] = field(default=None, repr=False)
    adaptive_gaussian_threshold: Optional[np.ndarray] = field(default=None, repr=False)
    otsu_threshold: Optional[np.ndarray] = field(default=None, repr=False)
    otsu_value: float = 0.0

    # Morphological stage outputs
    opened_mask: Optional[np.ndarray] = field(default=None, repr=False)
    closed_mask: Optional[np.ndarray] = field(default=None, repr=False)

    # Statistics and diagnostics
    mask_statistics: Dict[str, Any] = field(default_factory=dict)
    stages_applied: List[str] = field(default_factory=list)
    processing_time_ms: float = 0.0

    def has_mask(self) -> bool:
        """Return True when a clean binary mask was produced."""
        return self.binary_mask is not None

    def has_edges(self) -> bool:
        """Return True when an edge map was produced."""
        return self.edge_map is not None


# ---------------------------------------------------------------------------
# Internal image validation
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
# SegmentationEngine
# ---------------------------------------------------------------------------

class SegmentationEngine:
    """
    Coordinate the full image segmentation and edge detection pipeline.

    One engine instance should be created per application run and reused
    across frames.  Pass a ``SegmentationConfig`` to customise which
    stages execute and with what parameters.

    Parameters
    ----------
    config:
        Pipeline configuration.  When omitted the default configuration
        is used: binary + adaptive + Otsu thresholding, Canny edges,
        morphological opening and closing.

    Attributes
    ----------
    _config : SegmentationConfig
        Active pipeline configuration.
    _thresholder : ThresholdingProcessor
        Handles binary, adaptive, and Otsu thresholding.
    _edge_detector : EdgeDetector
        Handles Canny and optional Sobel edge detection.
    _morph : MorphologicalProcessor
        Handles erosion, dilation, opening, and closing.
    _mask_processor : MaskProcessor
        Validates masks and computes statistics.
    _frames_processed : int
        Total ``segment_image`` calls since construction or last reset.
    _total_processing_time : float
        Cumulative wall-clock time in seconds.
    _last_processing_time : float
        Time taken by the most recent call.
    _last_stages_applied : list[str]
        Stage names from the most recent call.

    Usage
    -----
        engine   = SegmentationEngine()
        result   = engine.segment_image(gray_frame)

        # Access outputs
        mask  = result.binary_mask
        edges = result.edge_map
        stats = result.mask_statistics
    """

    def __init__(self, config: Optional[SegmentationConfig] = None) -> None:
        self._config: SegmentationConfig = config or SegmentationConfig()

        # Processing components — created once, reused across frames
        self._thresholder: ThresholdingProcessor = ThresholdingProcessor(
            self._config
        )
        self._edge_detector: EdgeDetector = EdgeDetector(self._config)
        self._morph: MorphologicalProcessor = MorphologicalProcessor(
            self._config
        )
        self._mask_processor: MaskProcessor = MaskProcessor()

        # Performance tracking
        self._frames_processed: int = 0
        self._total_processing_time: float = 0.0
        self._last_processing_time: float = 0.0
        self._last_stages_applied: List[str] = []

        logger.info(
            "SegmentationEngine initialised — config: %s", self._config
        )

    # ------------------------------------------------------------------
    # Configuration management
    # ------------------------------------------------------------------

    @property
    def config(self) -> SegmentationConfig:
        """Return the active pipeline configuration."""
        return self._config

    def update_config(self, config: SegmentationConfig) -> None:
        """
        Replace the active configuration and propagate it to all components.

        Parameters
        ----------
        config:
            A validated SegmentationConfig.
        """
        self._config = config
        self._thresholder.update_config(config)
        self._edge_detector.update_config(config)
        self._morph.update_config(config)
        logger.info("SegmentationEngine config updated: %s", config)

    # ------------------------------------------------------------------
    # Primary public API
    # ------------------------------------------------------------------

    def segment_image(
        self,
        image: np.ndarray,
        config: Optional[SegmentationConfig] = None,
    ) -> SegmentationResult:
        """
        Run *image* through the full segmentation pipeline.

        Executes both the thresholding+morphology workflow and the Canny
        edge detection workflow.  Which thresholding method feeds the
        morphological cleanup is determined by this priority order:

        1. Otsu thresholding          (if ``config.enable_otsu``)
        2. Binary thresholding        (if ``config.enable_binary``)
        3. Adaptive Gaussian          (if ``config.enable_adaptive``)

        The first enabled method provides the mask that morphological
        opening/closing operates on.  The binary_mask in the result is
        the final cleaned mask.

        Individual raw threshold outputs are always stored in the result
        for every enabled method so the visualizer can compare them.

        The original *image* array is never mutated.

        Parameters
        ----------
        image:
            Input frame.  Must be a uint8 ndarray, 2-D or 3-D.
            Typically the output of ``PreprocessingEngine.process_frame``.
        config:
            Optional per-call configuration override.  If supplied it
            replaces the engine's default config for this call only.

        Returns
        -------
        SegmentationResult
            Dataclass containing all stage outputs, statistics, and
            timing information.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        SegmentationError
            If any processing stage raises an unexpected error.
        """
        _validate_image(image)

        cfg = config if config is not None else self._config
        stages: List[str] = []
        t_start = time.perf_counter()

        # Keep the original untouched
        original = image.copy()
        result = SegmentationResult(original=original)

        try:
            # ==============================================================
            # THRESHOLDING WORKFLOW
            # ==============================================================

            # Use a temporary thresholder with the per-call config if needed
            thr = (
                ThresholdingProcessor(cfg)
                if config is not None
                else self._thresholder
            )

            # Primary mask candidate (used for morphological cleanup)
            primary_mask: Optional[np.ndarray] = None

            # --- Binary threshold ----------------------------------------
            if cfg.enable_binary:
                bt = thr.binary_threshold(image)
                result.binary_threshold = bt
                stages.append("binary_threshold")
                if primary_mask is None:
                    primary_mask = bt

            # --- Adaptive thresholds (mean + Gaussian) -------------------
            if cfg.enable_adaptive:
                result.adaptive_mean_threshold = thr.adaptive_mean_threshold(image)
                result.adaptive_gaussian_threshold = thr.adaptive_gaussian_threshold(image)
                stages.append("adaptive_threshold")
                if primary_mask is None:
                    result.adaptive_gaussian_threshold = thr.adaptive_gaussian_threshold(image)
                    primary_mask = result.adaptive_gaussian_threshold

            # --- Otsu threshold ------------------------------------------
            if cfg.enable_otsu:
                otsu_img, otsu_val = thr.otsu_threshold(image)
                result.otsu_threshold = otsu_img
                result.otsu_value = otsu_val
                stages.append(f"otsu_threshold(val={otsu_val:.1f})")
                # Otsu takes priority as the morphological input when available
                primary_mask = otsu_img

            # ==============================================================
            # MORPHOLOGICAL CLEANUP WORKFLOW
            # ==============================================================

            morph = (
                MorphologicalProcessor(cfg)
                if config is not None
                else self._morph
            )

            if primary_mask is not None:
                cleaned = primary_mask.copy()

                if cfg.enable_opening:
                    cleaned = morph.opening(cleaned)
                    result.opened_mask = cleaned.copy()
                    stages.append("morphological_opening")

                if cfg.enable_closing:
                    cleaned = morph.closing(cleaned)
                    result.closed_mask = cleaned.copy()
                    stages.append("morphological_closing")

                result.binary_mask = cleaned

                # Mask statistics
                result.mask_statistics = (
                    self._mask_processor.get_mask_statistics(cleaned)
                )

            # ==============================================================
            # EDGE DETECTION WORKFLOW  (independent)
            # ==============================================================

            ed = (
                EdgeDetector(cfg)
                if config is not None
                else self._edge_detector
            )

            result.edge_map = ed.detect_canny_edges(image)
            stages.append(
                f"canny({cfg.canny_lower},{cfg.canny_upper})"
            )

        except (InvalidImageError, SegmentationError):
            raise
        except Exception as exc:
            raise SegmentationError(
                f"Unexpected error during segmentation: {exc}"
            ) from exc

        # --- Performance tracking ----------------------------------------
        elapsed = time.perf_counter() - t_start
        self._frames_processed += 1
        self._total_processing_time += elapsed
        self._last_processing_time = elapsed
        self._last_stages_applied = stages

        result.stages_applied = stages
        result.processing_time_ms = round(elapsed * 1000, 3)

        logger.debug(
            "segment_image #%d: stages=[%s] time=%.3f ms",
            self._frames_processed,
            ", ".join(stages),
            elapsed * 1000,
        )
        return result

    # ------------------------------------------------------------------
    # Individual stage methods
    # ------------------------------------------------------------------

    def apply_binary_threshold(
        self,
        image: np.ndarray,
        config: Optional[SegmentationConfig] = None,
    ) -> np.ndarray:
        """
        Apply fixed binary thresholding, independent of the full pipeline.

        Parameters
        ----------
        image:
            uint8 ndarray (grayscale or BGR).
        config:
            Optional per-call override for threshold parameters.

        Returns
        -------
        np.ndarray
            Binary output, same spatial size, dtype uint8.
        """
        _validate_image(image)
        thr = ThresholdingProcessor(config) if config else self._thresholder
        return thr.binary_threshold(image)

    def apply_adaptive_threshold(
        self,
        image: np.ndarray,
        config: Optional[SegmentationConfig] = None,
    ) -> np.ndarray:
        """
        Apply adaptive Gaussian thresholding, independent of the full pipeline.

        Parameters
        ----------
        image:
            uint8 ndarray (grayscale or BGR).
        config:
            Optional per-call override for threshold parameters.

        Returns
        -------
        np.ndarray
            Binary output, same spatial size, dtype uint8.
        """
        _validate_image(image)
        thr = ThresholdingProcessor(config) if config else self._thresholder
        return thr.adaptive_gaussian_threshold(image)

    def apply_otsu_threshold(
        self,
        image: np.ndarray,
        config: Optional[SegmentationConfig] = None,
    ) -> np.ndarray:
        """
        Apply Otsu automatic thresholding, independent of the full pipeline.

        Parameters
        ----------
        image:
            uint8 ndarray (grayscale or BGR).
        config:
            Optional per-call override.

        Returns
        -------
        np.ndarray
            Binary output, same spatial size, dtype uint8.
        """
        _validate_image(image)
        thr = ThresholdingProcessor(config) if config else self._thresholder
        result_img, _ = thr.otsu_threshold(image)
        return result_img

    def detect_edges(
        self,
        image: np.ndarray,
        config: Optional[SegmentationConfig] = None,
    ) -> np.ndarray:
        """
        Run Canny edge detection, independent of the full pipeline.

        Parameters
        ----------
        image:
            uint8 ndarray (grayscale or BGR).
        config:
            Optional per-call override for Canny parameters.

        Returns
        -------
        np.ndarray
            Binary edge map, dtype uint8.
        """
        _validate_image(image)
        ed = EdgeDetector(config) if config else self._edge_detector
        return ed.detect_canny_edges(image)

    def apply_morphology(
        self,
        image: np.ndarray,
        operation: str,
        config: Optional[SegmentationConfig] = None,
    ) -> np.ndarray:
        """
        Apply a single morphological operation, independent of the pipeline.

        Parameters
        ----------
        image:
            uint8 ndarray (binary or grayscale).
        operation:
            One of ``"erode"``, ``"dilate"``, ``"opening"``,
            ``"closing"``.
        config:
            Optional per-call override for kernel parameters.

        Returns
        -------
        np.ndarray
            Morphologically processed image, same shape and dtype.

        Raises
        ------
        ValueError
            If ``operation`` is not a recognised name.
        """
        _validate_image(image)
        morph = MorphologicalProcessor(config) if config else self._morph

        op = operation.strip().lower()
        dispatch = {
            "erode":   morph.erode,
            "dilate":  morph.dilate,
            "opening": morph.opening,
            "closing": morph.closing,
        }
        if op not in dispatch:
            raise ValueError(
                f"Unknown morphological operation '{operation}'. "
                f"Valid options: {sorted(dispatch.keys())}."
            )
        return dispatch[op](image)

    # ------------------------------------------------------------------
    # Statistics and diagnostics
    # ------------------------------------------------------------------

    def get_segmentation_info(self) -> Dict[str, Any]:
        """
        Return runtime statistics for the engine.

        Returns
        -------
        dict
            Keys:

            ``frames_processed``
                Total ``segment_image`` calls since construction or
                last ``reset_stats``.
            ``total_processing_time_ms``
                Cumulative wall-clock time in milliseconds.
            ``average_processing_time_ms``
                Mean time per frame, or ``0.0`` if no frames processed.
            ``last_processing_time_ms``
                Time taken by the most recent call.
            ``last_stages_applied``
                Stage names from the most recent call.
            ``config``
                The active SegmentationConfig as a plain dict.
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
        Reset performance counters without affecting pipeline configuration.
        """
        self._frames_processed = 0
        self._total_processing_time = 0.0
        self._last_processing_time = 0.0
        self._last_stages_applied = []
        logger.debug("SegmentationEngine: performance stats reset.")

    def __repr__(self) -> str:
        return (
            f"SegmentationEngine("
            f"frames_processed={self._frames_processed}, "
            f"config={self._config!r})"
        )
