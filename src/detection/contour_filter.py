"""
detection.contour_filter
------------------------
Configurable filtering of extracted contours.

ContourFilter decides which contours represent real objects and
which are noise (tiny specks) or irrelevant (frame-sized blobs).  The
class is deliberately independent of contour extraction and property
calculation so it can be reused anywhere a contour list needs
cleaning.

Filter criteria
---------------
1. Contour area       - ``cv2.contourArea`` within
                        ``[min_contour_area, max_contour_area]``.
2. Bounding-box width - within ``[min_bbox_width, max_bbox_width]``.
3. Bounding-box height - within ``[min_bbox_height, max_bbox_height]``.
4. Aspect ratio       - ``width / height`` within
                        ``[min_aspect_ratio, max_aspect_ratio]``.

A contour is accepted only when it passes **every** enabled criterion.
Every criterion limit can be relaxed by configuring the matching
``min_*``/``max_*`` values, so no shape assumption is baked in.

Usage
-----
    from src.detection.contour_filter import ContourFilter
    from src.detection.detection_config import DetectionConfig

    cfg = DetectionConfig(min_contour_area=200.0)
    flt = ContourFilter(cfg)
    accepted, rejected = flt.filter(contours)
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.detection.detection_config import DetectionConfig
from src.detection.exceptions import ContourFilterError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# ContourFilter
# ---------------------------------------------------------------------------

class ContourFilter:
    """
    Filter extracted contours by area, size, and aspect ratio.

    Parameters
    ----------
    config:
        Detection configuration supplying every filter limit.

    Attributes
    ----------
    _config : DetectionConfig
        Active filter configuration.
    _last_rejection_reasons : dict
        Mapping from rejection reason to count for the most recent
        ``filter`` call - useful for tuning.
    """

    def __init__(self, config: Optional[DetectionConfig] = None) -> None:
        self._config: DetectionConfig = config or DetectionConfig()
        self._last_rejection_reasons: dict = {}
        logger.debug("ContourFilter initialised - config: %s", self._config)

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @property
    def config(self) -> DetectionConfig:
        """Return the active configuration."""
        return self._config

    def update_config(self, config: DetectionConfig) -> None:
        """Replace the active configuration."""
        self._config = config
        logger.debug("ContourFilter config updated: %s", config)

    @property
    def last_rejection_reasons(self) -> dict:
        """Rejection-reason counts from the most recent ``filter`` call."""
        return dict(self._last_rejection_reasons)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def filter(
        self,
        contours: List[np.ndarray],
        config: Optional[DetectionConfig] = None,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Split *contours* into accepted and rejected lists.

        Parameters
        ----------
        contours:
            Contour list as returned by ``cv2.findContours``.  May be
            empty.  ``None`` is treated as an empty list for
            convenience.
        config:
            Optional per-call configuration override.

        Returns
        -------
        tuple[list, list]
            ``(accepted, rejected)`` - both lists preserve the input
            order of the contours they contain.

        Raises
        ------
        ContourFilterError
            If a contour is structurally malformed.
        """
        cfg = config if config is not None else self._config

        if contours is None:
            contours = []

        reasons: dict = {}
        accepted: List[np.ndarray] = []
        rejected: List[np.ndarray] = []

        for contour in contours:
            reason = self._evaluate(contour, cfg)
            if reason is None:
                accepted.append(contour)
            else:
                rejected.append(contour)
                reasons[reason] = reasons.get(reason, 0) + 1

        self._last_rejection_reasons = reasons

        logger.debug(
            "filter: %d input â†’ %d accepted, %d rejected (%s)",
            len(contours),
            len(accepted),
            len(rejected),
            reasons,
        )
        return accepted, rejected

    def is_accepted(
        self,
        contour: np.ndarray,
        config: Optional[DetectionConfig] = None,
    ) -> bool:
        """
        Return True when a single contour passes every filter.

        Parameters
        ----------
        contour:
            One contour array.
        config:
            Optional per-call configuration override.
        """
        cfg = config if config is not None else self._config
        return self._evaluate(contour, cfg) is None

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _evaluate(
        self, contour: np.ndarray, cfg: DetectionConfig
    ) -> Optional[str]:
        """
        Evaluate all filter criteria for one contour.

        Returns
        -------
        str or None
            ``None`` when the contour is accepted; otherwise a short
            rejection reason string.
        """
        if not isinstance(contour, np.ndarray):
            raise ContourFilterError(
                f"Contour must be a numpy.ndarray, got "
                f"{type(contour).__name__}."
            )
        if contour.size == 0:
            return "empty_contour"
        if contour.ndim != 3 or contour.shape[1] != 1:
            return "malformed_contour"

        # --- Criterion 1: contour area --------------------------------
        area = float(cv2.contourArea(contour))
        if area < cfg.min_contour_area:
            return "min_area"
        if area > cfg.max_contour_area:
            return "max_area"

        # --- Criterion 2/3: bounding-box dimensions --------------------
        x, y, w, h = cv2.boundingRect(contour)
        if w < cfg.min_bbox_width:
            return "min_width"
        if w > cfg.max_bbox_width:
            return "max_width"
        if h < cfg.min_bbox_height:
            return "min_height"
        if h > cfg.max_bbox_height:
            return "max_height"

        # --- Criterion 4: aspect ratio ---------------------------------
        if h == 0:
            return "zero_height"
        aspect_ratio = w / h
        if aspect_ratio < cfg.min_aspect_ratio:
            return "min_aspect"
        if aspect_ratio > cfg.max_aspect_ratio:
            return "max_aspect"

        return None

    def __repr__(self) -> str:
        return f"ContourFilter(config={self._config!r})"
