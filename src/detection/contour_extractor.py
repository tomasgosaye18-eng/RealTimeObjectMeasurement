"""
detection.contour_extractor
----------------------------
Contour extraction from binary segmentation masks.

ContourExtractor wraps ``cv2.findContours`` with:

- Strict input validation (2-D uint8 binary mask).
- Safe handling of the OpenCV 3.x vs 4.x return-value difference
  (3.x returns ``(image, contours, hierarchy)``; 4.x returns
  ``(contours, hierarchy)``).
- Configurable retrieval mode and approximation method.
- Guaranteed non-mutation of the caller's mask.

The default configuration retrieves only **external** contours
(``cv2.RETR_EXTERNAL``) and compresses redundant segments
(``cv2.CHAIN_APPROX_SIMPLE``), which is the standard combination for
object detection on filled binary masks.

Usage
-----
    from src.detection.contour_extractor import ContourExtractor

    extractor = ContourExtractor()
    contours  = extractor.extract(binary_mask)
    for cnt in contours:
        area = cv2.contourArea(cnt)
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.detection.detection_config import DetectionConfig
from src.detection.exceptions import (
    ContourExtractionError,
    InvalidMaskError,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def validate_binary_mask(mask: Optional[np.ndarray]) -> None:
    """
    Raise InvalidMaskError when *mask* is not a usable binary mask.

    Requirements:

    1. A non-None ``numpy.ndarray``.
    2. Two-dimensional (single channel).
    3. dtype ``uint8``.
    4. Non-zero size.

    Parameters
    ----------
    mask:
        Candidate binary mask.

    Raises
    ------
    InvalidMaskError
        If any requirement fails.
    """
    if mask is None:
        raise InvalidMaskError("Binary mask must not be None.")
    if not isinstance(mask, np.ndarray):
        raise InvalidMaskError(
            f"Binary mask must be a numpy.ndarray, "
            f"got {type(mask).__name__}."
        )
    if mask.size == 0:
        raise InvalidMaskError("Binary mask is empty (zero elements).")
    if mask.ndim != 2:
        raise InvalidMaskError(
            f"Binary mask must be 2-D (single channel), got {mask.ndim}-D "
            f"with shape {mask.shape}."
        )
    if mask.dtype != np.uint8:
        raise InvalidMaskError(
            f"Binary mask must have dtype uint8, got {mask.dtype}."
        )


# ---------------------------------------------------------------------------
# ContourExtractor
# ---------------------------------------------------------------------------

class ContourExtractor:
    """
    Extract contours from a binary segmentation mask.

    Parameters
    ----------
    config:
        Detection configuration supplying the retrieval mode and
        approximation method.  Defaults are ``cv2.RETR_EXTERNAL``
        and ``cv2.CHAIN_APPROX_SIMPLE``.

    Attributes
    ----------
    _config : DetectionConfig
        Active configuration.
    _masks_processed : int
        Total ``extract`` calls since construction.

    Notes
    -----
    The input mask is **never modified** - ``cv2.findContours`` may
    modify its source array in some OpenCV builds, so a copy is
    always passed.
    """

    def __init__(self, config: Optional[DetectionConfig] = None) -> None:
        self._config: DetectionConfig = config or DetectionConfig()
        self._masks_processed: int = 0
        logger.debug(
            "ContourExtractor initialised - retrieval=%s approx=%s",
            self._config.retrieval_mode,
            self._config.approx_method,
        )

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
        logger.debug("ContourExtractor config updated: %s", config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        binary_mask: np.ndarray,
        config: Optional[DetectionConfig] = None,
    ) -> List[np.ndarray]:
        """
        Extract contours from *binary_mask*.

        An empty (all-background) mask is valid input and simply
        yields an empty list - it is not an error.

        Parameters
        ----------
        binary_mask:
            2-D uint8 array, conventionally 0 = background and
            255 = foreground (any non-zero pixel is treated as
            foreground by OpenCV).
        config:
            Optional per-call configuration override.

        Returns
        -------
        list[np.ndarray]
            Contours in the format returned by ``cv2.findContours``:
            each is an ``(N, 1, 2)`` int32 array.  The list may be
            empty when the mask contains no foreground.

        Raises
        ------
        InvalidMaskError
            If *binary_mask* fails structural validation.
        ContourExtractionError
            If OpenCV returns an unexpected result structure.
        """
        validate_binary_mask(binary_mask)

        cfg = config if config is not None else self._config
        self._masks_processed += 1

        # findContours may modify its input in some builds - pass a copy.
        mask_copy = binary_mask.copy()

        try:
            raw = cv2.findContours(
                mask_copy,
                cfg.retrieval_mode,
                cfg.approx_method,
            )
        except cv2.error as exc:
            raise ContourExtractionError(
                f"cv2.findContours failed: {exc}"
            ) from exc

        contours: List[np.ndarray] = self._unpack_result(raw)

        logger.debug(
            "extract #%d: shape=%s → %d contours",
            self._masks_processed,
            binary_mask.shape,
            len(contours),
        )
        return contours

    def extract_with_hierarchy(
        self,
        binary_mask: np.ndarray,
        config: Optional[DetectionConfig] = None,
    ) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
        """
        Extract contours together with the hierarchy array.

        The hierarchy is useful for containment analysis (holes,
        nested objects).  For plain external-contour detection the
        plain ``extract`` method is sufficient.

        Returns
        -------
        tuple[list[np.ndarray], np.ndarray or None]
            ``(contours, hierarchy)``.  ``hierarchy`` is ``None``
            when no contours were found.
        """
        validate_binary_mask(binary_mask)

        cfg = config if config is not None else self._config
        mask_copy = binary_mask.copy()

        try:
            raw = cv2.findContours(
                mask_copy,
                cfg.retrieval_mode,
                cfg.approx_method,
            )
        except cv2.error as exc:
            raise ContourExtractionError(
                f"cv2.findContours failed: {exc}"
            ) from exc

        contours, hierarchy = self._unpack_result_with_hierarchy(raw)
        return contours, hierarchy

    # ------------------------------------------------------------------
    # OpenCV version handling
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack_result(raw: tuple) -> List[np.ndarray]:
        """
        Normalise the ``cv2.findContours`` return value across versions.

        OpenCV 3.x: ``(image, contours, hierarchy)``
        OpenCV 4.x: ``(contours, hierarchy)``

        This helper inspects the tuple length and element types so it
        works on both.
        """
        contours, _ = ContourExtractor._unpack_result_with_hierarchy(raw)
        return contours

    @staticmethod
    def _unpack_result_with_hierarchy(
        raw: tuple,
    ) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
        """
        Normalise ``cv2.findContours`` output and return both parts.

        Raises
        ------
        ContourExtractionError
            If the result structure cannot be recognised.
        """
        if not isinstance(raw, tuple) or len(raw) not in (2, 3):
            raise ContourExtractionError(
                f"Unexpected cv2.findContours return structure: "
                f"{type(raw).__name__} of length "
                f"{len(raw) if isinstance(raw, tuple) else 'n/a'}."
            )

        if len(raw) == 2:
            # OpenCV 4.x: (contours, hierarchy)
            contours, hierarchy = raw
        else:
            # OpenCV 3.x: (image, contours, hierarchy)
            _, contours, hierarchy = raw

        if not isinstance(contours, (list, tuple)):
            raise ContourExtractionError(
                f"Contours part of findContours result has unexpected "
                f"type {type(contours).__name__}."
            )

        # Hierarchy is None or an empty array when there are no contours
        hierarchy_out: Optional[np.ndarray] = None
        if hierarchy is not None and getattr(hierarchy, "size", 0) > 0:
            hierarchy_out = hierarchy

        # Normalise contours to a plain list
        return list(contours), hierarchy_out

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_info(self) -> dict:
        """Return runtime statistics for the extractor."""
        return {
            "masks_processed": self._masks_processed,
            "retrieval_mode": self._config.retrieval_mode,
            "approx_method": self._config.approx_method,
        }

    def __repr__(self) -> str:
        return (
            f"ContourExtractor(masks_processed={self._masks_processed}, "
            f"config={self._config!r})"
        )
