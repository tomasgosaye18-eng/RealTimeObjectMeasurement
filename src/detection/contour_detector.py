"""
detection.contour_detector
--------------------------
Central coordinator for the contour-based object detection pipeline.

ContourDetector owns one instance of each processing component and
routes the binary mask from Phase 4 through the detection stages:

    Binary mask (Phase 4)
        â”‚
        â–¼
    Input validation
        â”‚
        â–¼
    Contour extraction      (ContourExtractor)
        â”‚
        â–¼
    Contour filtering       (ContourFilter)
        â”‚
        â–¼
    Bounding-box calc       (BoundingBoxCalculator)
        â”‚
        â–¼
    Property calculation    (ObjectPropertyCalculator)
        â”‚
        â–¼
    DetectionResult

Callers interact only with ``detect``; the individual components are
kept as separate, independently reusable responsibilities.

Phase 4 integration
-------------------
The engine consumes ``SegmentationResult.binary_mask`` directly:

    from src.segmentation import SegmentationEngine
    from src.detection  import ContourDetector

    seg = SegmentationEngine()
    det = ContourDetector()

    seg_result = seg.segment_image(enhanced_frame)
    det_result = det.detect(seg_result.binary_mask)

All measurements are pixel-based; no physical-unit conversion is
performed in this phase.

Performance notes
-----------------
- Component objects are created once at engine construction and
  reused across frames.
- Timing data (per-call and rolling average) is collected with
  ``time.perf_counter`` and exposed through ``get_detection_info``.
- The input mask is never mutated.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from src.detection.bounding_box import BoundingBoxCalculator
from src.detection.contour_extractor import ContourExtractor
from src.detection.contour_filter import ContourFilter
from src.detection.detection_config import DetectionConfig
from src.detection.detection_result import (
    DetectionResult,
    DetectionStatus,
)
from src.detection.exceptions import (
    DetectionError,
    InvalidMaskError,
    ObjectPropertyError,
)
from src.detection.object_properties import ObjectPropertyCalculator
from src.detection.contour_extractor import validate_binary_mask
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# ContourDetector
# ---------------------------------------------------------------------------

class ContourDetector:
    """
    Coordinate the full contour-based object detection pipeline.

    One detector instance should be created per application run and
    reused across frames.  Pass a ``DetectionConfig`` to customise
    extraction modes and filter limits.

    Parameters
    ----------
    config:
        Detection pipeline configuration.  When omitted the default
        configuration is used: external contours, simple
        approximation, minimum area 100 px, permissive dimension
        and aspect-ratio limits.

    Attributes
    ----------
    _config : DetectionConfig
        Active pipeline configuration.
    _extractor : ContourExtractor
        Contour extraction component.
    _filter : ContourFilter
        Contour filtering component.
    _bbox_calculator : BoundingBoxCalculator
        Bounding-rectangle component.
    _property_calculator : ObjectPropertyCalculator
        Property-calculation component.
    _masks_processed : int
        Total ``detect`` calls since construction or last reset.
    _total_processing_time : float
        Cumulative wall-clock time in seconds.
    _last_processing_time : float
        Time taken by the most recent call.

    Usage
    -----
        detector = ContourDetector()
        result   = detector.detect(binary_mask)

        for obj in result.objects:
            print(obj.object_id, obj.bbox.width, obj.bbox.height)
    """

    def __init__(self, config: Optional[DetectionConfig] = None) -> None:
        self._config: DetectionConfig = config or DetectionConfig()

        # Processing components - created once, reused across frames
        self._extractor: ContourExtractor = ContourExtractor(self._config)
        self._filter: ContourFilter = ContourFilter(self._config)
        self._bbox_calculator: BoundingBoxCalculator = BoundingBoxCalculator()
        self._property_calculator: ObjectPropertyCalculator = (
            ObjectPropertyCalculator()
        )

        # Performance tracking
        self._masks_processed: int = 0
        self._total_processing_time: float = 0.0
        self._last_processing_time: float = 0.0

        logger.info("ContourDetector initialised - config: %s", self._config)

    # ------------------------------------------------------------------
    # Configuration management
    # ------------------------------------------------------------------

    @property
    def config(self) -> DetectionConfig:
        """Return the active pipeline configuration."""
        return self._config

    def update_config(self, config: DetectionConfig) -> None:
        """
        Replace the active configuration and propagate it to the
        extraction and filtering components.

        Parameters
        ----------
        config:
            A validated DetectionConfig.
        """
        self._config = config
        self._extractor.update_config(config)
        self._filter.update_config(config)
        logger.info("ContourDetector config updated: %s", config)

    # ------------------------------------------------------------------
    # Primary public API
    # ------------------------------------------------------------------

    def detect(
        self,
        binary_mask: np.ndarray,
        config: Optional[DetectionConfig] = None,
    ) -> DetectionResult:
        """
        Run *binary_mask* through the full detection pipeline.

        The pipeline stages are:

        1. Input validation.
        2. Contour extraction.
        3. Contour filtering.
        4. Bounding-box calculation.
        5. Object-property calculation.
        6. Detection-result creation.

        An empty (all-background) mask is valid input and produces a
        zero-object ``DetectionResult`` with
        ``status.success == True``.

        Parameters
        ----------
        binary_mask:
            2-D uint8 binary mask, typically
            ``SegmentationResult.binary_mask`` from Phase 4.
        config:
            Optional per-call configuration override.  If supplied it
            replaces the engine's default config for this call only.

        Returns
        -------
        DetectionResult
            Dataclass containing every detected object, counts, and
            timing information.

        Raises
        ------
        InvalidMaskError
            If *binary_mask* fails structural validation.
        DetectionError
            If any pipeline stage raises an unexpected error.
        """
        # --- Stage 1: input validation --------------------------------
        validate_binary_mask(binary_mask)

        cfg = config if config is not None else self._config
        extractor = (
            ContourExtractor(cfg) if config is not None else self._extractor
        )
        contour_filter = (
            ContourFilter(cfg) if config is not None else self._filter
        )

        t_start = time.perf_counter()
        mask_shape = binary_mask.shape

        try:
            # --- Stage 2: contour extraction --------------------------
            contours = extractor.extract(binary_mask, cfg)

            # --- Stage 3: contour filtering ---------------------------
            accepted, rejected = contour_filter.filter(contours, cfg)

            # --- Stages 4 + 5: bounding boxes and properties -----------
            objects: List = []
            for object_id, contour in enumerate(accepted):
                bbox = self._bbox_calculator.from_contour(contour)
                obj = self._property_calculator.calculate(
                    contour=contour,
                    object_id=object_id,
                    bbox=bbox,
                )
                objects.append(obj)

        except (InvalidMaskError, ObjectPropertyError, DetectionError):
            raise
        except Exception as exc:
            raise DetectionError(
                f"Unexpected error during detection: {exc}"
            ) from exc

        # --- Stage 6: result creation -----------------------------------
        elapsed = time.perf_counter() - t_start
        self._masks_processed += 1
        self._total_processing_time += elapsed
        self._last_processing_time = elapsed

        object_count = len(objects)
        if object_count > 0:
            message = (
                f"{object_count} object(s) detected "
                f"({len(contours)} contour(s) found, "
                f"{len(rejected)} rejected)"
            )
        elif len(contours) > 0:
            message = (
                f"No contours passed filtering "
                f"({len(contours)} found, all rejected)"
            )
        else:
            message = "No contours found in the mask"

        result = DetectionResult(
            objects=objects,
            object_count=object_count,
            total_contours_found=len(contours),
            total_contours_accepted=object_count,
            processing_time_ms=round(elapsed * 1000, 3),
            mask_shape=mask_shape,
            status=DetectionStatus(success=True, message=message),
        )

        logger.debug(
            "detect #%d: shape=%s â†’ %d/%d accepted, time=%.3f ms",
            self._masks_processed,
            mask_shape,
            object_count,
            len(contours),
            elapsed * 1000,
        )
        logger.info("Detection: %s", message)
        return result

    # ------------------------------------------------------------------
    # Convenience wrappers
    # ------------------------------------------------------------------

    def detect_from_segmentation_result(
        self,
        segmentation_result,
        config: Optional[DetectionConfig] = None,
    ) -> DetectionResult:
        """
        Detect objects from a Phase 4 ``SegmentationResult``.

        This is the primary integration entry point: it pulls
        ``binary_mask`` out of the segmentation result and delegates
        to ``detect``.

        Parameters
        ----------
        segmentation_result:
            ``SegmentationResult`` returned by
            ``SegmentationEngine.segment_image``.

        Returns
        -------
        DetectionResult
            Detection outcome for the mask.

        Raises
        ------
        InvalidMaskError
            If the segmentation result carries no binary mask or an
            invalid one.
        """
        from src.segmentation.segmentation_engine import SegmentationResult

        if not isinstance(segmentation_result, SegmentationResult):
            raise InvalidMaskError(
                "segmentation_result must be a SegmentationResult "
                f"instance, got {type(segmentation_result).__name__}."
            )
        if segmentation_result.binary_mask is None:
            raise InvalidMaskError(
                "SegmentationResult carries no binary mask - enable "
                "thresholding in the segmentation configuration."
            )
        return self.detect(segmentation_result.binary_mask, config)

    # ------------------------------------------------------------------
    # Statistics and diagnostics
    # ------------------------------------------------------------------

    def get_detection_info(self) -> Dict[str, Any]:
        """
        Return runtime statistics for the engine.

        Returns
        -------
        dict
            Keys:

            ``masks_processed``
                Total ``detect`` calls.
            ``total_processing_time_ms``
                Cumulative wall-clock time in milliseconds.
            ``average_processing_time_ms``
                Mean time per mask, or ``0.0`` if none processed.
            ``last_processing_time_ms``
                Time for the most recent call.
            ``last_rejection_reasons``
                Rejection-reason counts from the most recent
                filtering stage.
            ``config``
                The active DetectionConfig as a plain dict.
        """
        avg = (
            (self._total_processing_time / self._masks_processed) * 1000
            if self._masks_processed > 0
            else 0.0
        )
        return {
            "masks_processed": self._masks_processed,
            "total_processing_time_ms": round(
                self._total_processing_time * 1000, 3
            ),
            "average_processing_time_ms": round(avg, 3),
            "last_processing_time_ms": round(
                self._last_processing_time * 1000, 3
            ),
            "last_rejection_reasons": self._filter.last_rejection_reasons,
            "config": self._config.as_dict(),
        }

    def reset_stats(self) -> None:
        """Reset performance counters without affecting configuration."""
        self._masks_processed = 0
        self._total_processing_time = 0.0
        self._last_processing_time = 0.0
        logger.debug("ContourDetector: performance stats reset.")

    def __repr__(self) -> str:
        return (
            f"ContourDetector("
            f"masks_processed={self._masks_processed}, "
            f"config={self._config!r})"
        )
