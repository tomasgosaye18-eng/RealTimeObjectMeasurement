"""
preprocessing.image_normalizer
--------------------------------
Min-max image normalisation for the preprocessing pipeline.

ImageNormalizer rescales pixel values to a target range (default 0-255)
using OpenCV's ``cv2.normalize`` with ``NORM_MINMAX``.  It is designed
as an optional final step in the pipeline that scales the dynamic range
of an enhanced image before it reaches the segmentation stage.

Design decisions
----------------
- Normalisation is **opt-in** in the pipeline.  It must not be forced
  for every frame because it can suppress absolute intensity differences
  that are measurement-relevant.
- The output is always cast to uint8 so it remains compatible with
  FrameManager and downstream modules.
- Input images are never modified; a new array is returned every call.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from src.preprocessing.exceptions import InvalidImageError, NormalizationError
from src.preprocessing.preprocessing_config import (
    DEFAULT_NORM_ALPHA,
    DEFAULT_NORM_BETA,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_image(image: Optional[np.ndarray], name: str = "image") -> None:
    """Raise InvalidImageError when *image* is not a usable ndarray."""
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


# ---------------------------------------------------------------------------
# ImageNormalizer
# ---------------------------------------------------------------------------

class ImageNormalizer:
    """
    Scale pixel values to a configurable target range.

    Uses ``cv2.normalize`` with ``NORM_MINMAX`` so that the minimum
    pixel value maps to *alpha* and the maximum maps to *beta*.

    The output is always cast to ``uint8``.  If the input already has
    dtype ``uint8`` and its range already covers [alpha, beta], the
    result will be numerically identical to the input.

    Usage
    -----
        normalizer = ImageNormalizer()
        scaled = normalizer.normalize(image)                # 0-255
        scaled = normalizer.normalize(image, alpha=0, beta=127)  # 0-127
    """

    def normalize(
        self,
        image: np.ndarray,
        alpha: float = DEFAULT_NORM_ALPHA,
        beta: float = DEFAULT_NORM_BETA,
    ) -> np.ndarray:
        """
        Apply min-max normalisation to *image*.

        Rescales the full pixel intensity range of the input so that
        the smallest value maps to *alpha* and the largest maps to
        *beta*.  The output is returned as uint8.

        Parameters
        ----------
        image:
            Input image.  May be 2-D (grayscale) or 3-D (color).
            Any numeric dtype is accepted (e.g. uint8, float32) so
            that this method can be used on intermediate float arrays
            if necessary.
        alpha:
            Lower bound of the output range.  Default: ``0.0``.
        beta:
            Upper bound of the output range.  Must be strictly greater
            than *alpha*.  Default: ``255.0``.

        Returns
        -------
        np.ndarray
            Normalised image, same shape as *image*, dtype uint8.

        Raises
        ------
        InvalidImageError
            If *image* is None, not an ndarray, empty, or not 2-D/3-D.
        NormalizationError
            If *alpha* >= *beta* (degenerate range) or if the OpenCV
            call returns an unexpected result.
        """
        _validate_image(image)
        self._validate_range(alpha, beta)

        normalised = np.zeros_like(image, dtype=np.float32)
        cv2.normalize(
            image.astype(np.float32),
            normalised,
            alpha=alpha,
            beta=beta,
            norm_type=cv2.NORM_MINMAX,
        )

        result = np.clip(normalised, alpha, beta).astype(np.uint8)

        if result.shape != image.shape:
            raise NormalizationError(
                "cv2.normalize returned an unexpected shape."
            )

        logger.debug(
            "normalize: input_dtype=%s shape=%s alpha=%.1f beta=%.1f "
            "→ output_dtype=%s min=%d max=%d",
            image.dtype, image.shape, alpha, beta,
            result.dtype, int(result.min()), int(result.max()),
        )
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_range(alpha: float, beta: float) -> None:
        """
        Raise NormalizationError when *alpha* >= *beta*.

        Parameters
        ----------
        alpha:
            Lower bound of the output range.
        beta:
            Upper bound of the output range.

        Raises
        ------
        NormalizationError
            If alpha >= beta.
        """
        if alpha >= beta:
            raise NormalizationError(
                f"alpha ({alpha}) must be strictly less than beta ({beta}). "
                "A degenerate range produces a constant output image."
            )
