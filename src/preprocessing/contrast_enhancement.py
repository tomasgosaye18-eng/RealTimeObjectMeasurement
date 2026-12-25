"""
preprocessing.contrast_enhancement
-------------------------------------
Contrast enhancement techniques for the preprocessing pipeline.

ContrastEnhancer provides two complementary methods:

1. **Histogram Equalisation** (global) — redistributes pixel intensities
   across the full 0-255 range, boosting overall contrast.  Best suited
   for images with a narrow intensity histogram.

2. **CLAHE** (Contrast Limited Adaptive Histogram Equalisation) — divides
   the image into small tiles and equalises each tile independently with
   a clip limit to prevent noise amplification.  Produces more natural
   results than global equalisation, especially in locally dark or bright
   regions common in real-world measurement scenes.

Both methods operate on grayscale images internally.  When a BGR image
is passed to ``apply_clahe``, the enhancement is applied to the
luminance (L) channel in CIELAB colour space and the colour information
is reconstructed, preserving hue and saturation.

Design decisions
----------------
- CLAHE objects are **cached** as instance attributes so they are not
  recreated for every frame, keeping real-time performance viable.
- The cache is invalidated automatically when CLAHE parameters change.
- Input images are never modified; every method returns a new array.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from src.preprocessing.exceptions import (
    ColorConversionError,
    InvalidImageError,
    InvalidParameterError,
)
from src.preprocessing.preprocessing_config import (
    DEFAULT_CLAHE_CLIP_LIMIT,
    DEFAULT_CLAHE_TILE_GRID_SIZE,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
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


def _to_grayscale_if_needed(image: np.ndarray) -> np.ndarray:
    """
    Return a grayscale view of *image*.

    If *image* is already 2-D (grayscale) it is returned as-is.
    If it is 3-D (BGR) it is converted with ``cv2.COLOR_BGR2GRAY``.

    Parameters
    ----------
    image:
        uint8 ndarray, 2-D or 3-D.

    Returns
    -------
    np.ndarray
        2-D uint8 grayscale array.
    """
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# ContrastEnhancer
# ---------------------------------------------------------------------------

class ContrastEnhancer:
    """
    Apply histogram-based contrast enhancement to images.

    Attributes
    ----------
    _clahe_cache : dict
        Maps ``(clip_limit, tile_w, tile_h)`` to a ``cv2.CLAHE`` object so
        that the same CLAHE instance is reused across frames with the
        same parameters.

    Usage
    -----
        enhancer = ContrastEnhancer()
        eq   = enhancer.histogram_equalization(gray_frame)
        clah = enhancer.apply_clahe(frame)                 # grayscale or BGR
    """

    def __init__(self) -> None:
        # Keyed by (clip_limit, tile_w, tile_h) → cv2.CLAHE instance
        self._clahe_cache: dict = {}

    # ------------------------------------------------------------------
    # Histogram equalisation
    # ------------------------------------------------------------------

    def histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """
        Apply global histogram equalisation to *image*.

        Redistributes pixel intensities so that they span the full 0-255
        range, improving global contrast.  Works on grayscale images; if
        a BGR image is supplied it is converted to grayscale first and
        the grayscale result is returned.

        Parameters
        ----------
        image:
            Input image, dtype uint8.  2-D (grayscale) or 3-D (BGR).

        Returns
        -------
        np.ndarray
            Equalised 2-D grayscale image, dtype uint8.

        Raises
        ------
        InvalidImageError
            If *image* fails structural validation.
        """
        _validate_image(image)

        gray = _to_grayscale_if_needed(image)
        result = cv2.equalizeHist(gray)

        logger.debug(
            "histogram_equalization: input_shape=%s → output_shape=%s",
            image.shape, result.shape,
        )
        return result

    # ------------------------------------------------------------------
    # CLAHE
    # ------------------------------------------------------------------

    def apply_clahe(
        self,
        image: np.ndarray,
        clip_limit: float = DEFAULT_CLAHE_CLIP_LIMIT,
        tile_grid_size: Tuple[int, int] = DEFAULT_CLAHE_TILE_GRID_SIZE,
    ) -> np.ndarray:
        """
        Apply CLAHE (Contrast Limited Adaptive Histogram Equalisation).

        For **grayscale** images: CLAHE is applied directly.

        For **BGR color** images: the image is converted to CIELAB colour
        space, CLAHE is applied to the L (lightness) channel only, and
        the image is reconstructed back to BGR.  Hue and saturation are
        preserved exactly.

        CLAHE objects are cached by ``(clip_limit, tile_w, tile_h)`` so
        that repeated calls with the same parameters do not create a new
        OpenCV object on every frame.

        Parameters
        ----------
        image:
            Input image, dtype uint8.  2-D (grayscale) or 3-D (BGR).
        clip_limit:
            Threshold for contrast limiting.  Higher values allow more
            contrast but risk amplifying noise.  Must be > 0.
            Default: ``2.0``.
        tile_grid_size:
            ``(width, height)`` of the tile grid.  Each tile is processed
            independently.  Smaller tiles produce stronger local
            enhancement.  Both values must be >= 1.
            Default: ``(8, 8)``.

        Returns
        -------
        np.ndarray
            Enhanced image with the **same shape** as *image* and
            dtype uint8.

            - Grayscale input  → 2-D grayscale output.
            - BGR input        → 3-D BGR output (colour preserved).

        Raises
        ------
        InvalidImageError
            If *image* fails structural validation.
        InvalidParameterError
            If *clip_limit* <= 0 or tile dimensions < 1.
        ColorConversionError
            If the LAB reconstruction fails for a colour image.
        """
        _validate_image(image)
        self._validate_clahe_params(clip_limit, tile_grid_size)

        clahe = self._get_clahe(clip_limit, tile_grid_size)

        if image.ndim == 2:
            result = clahe.apply(image)
            logger.debug(
                "apply_clahe (gray): clip=%.1f tile=%s → shape=%s",
                clip_limit, tile_grid_size, result.shape,
            )
            return result

        # --- Color path: work in LAB to leave chroma intact ---------------
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

        l_eq = clahe.apply(l_ch)

        lab_eq = cv2.merge((l_eq, a_ch, b_ch))
        result = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

        if result is None or result.shape != image.shape:
            raise ColorConversionError(
                "CLAHE LAB reconstruction produced an unexpected output shape."
            )

        logger.debug(
            "apply_clahe (BGR via LAB): clip=%.1f tile=%s → shape=%s",
            clip_limit, tile_grid_size, result.shape,
        )
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_clahe(
        self,
        clip_limit: float,
        tile_grid_size: Tuple[int, int],
    ) -> cv2.CLAHE:
        """
        Return a cached ``cv2.CLAHE`` object for the given parameters.

        A new object is created only when the parameter combination has
        not been seen before.

        Parameters
        ----------
        clip_limit:
            Contrast clip limit.
        tile_grid_size:
            ``(width, height)`` tile dimensions.

        Returns
        -------
        cv2.CLAHE
            Ready-to-use CLAHE object.
        """
        key = (clip_limit, int(tile_grid_size[0]), int(tile_grid_size[1]))
        if key not in self._clahe_cache:
            self._clahe_cache[key] = cv2.createCLAHE(
                clipLimit=clip_limit,
                tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
            )
            logger.debug("CLAHE object created and cached for key=%s", key)
        return self._clahe_cache[key]

    @staticmethod
    def _validate_clahe_params(
        clip_limit: float,
        tile_grid_size: Tuple[int, int],
    ) -> None:
        """
        Raise InvalidParameterError for out-of-range CLAHE parameters.

        Parameters
        ----------
        clip_limit:
            Must be strictly positive.
        tile_grid_size:
            2-tuple; each value must be >= 1.

        Raises
        ------
        InvalidParameterError
            If any value is out of range.
        """
        if clip_limit <= 0:
            raise InvalidParameterError(
                f"clip_limit must be > 0, got {clip_limit}."
            )
        if not (isinstance(tile_grid_size, (tuple, list)) and len(tile_grid_size) == 2):
            raise InvalidParameterError(
                f"tile_grid_size must be a 2-tuple, got {tile_grid_size!r}."
            )
        if tile_grid_size[0] < 1 or tile_grid_size[1] < 1:
            raise InvalidParameterError(
                f"tile_grid_size values must be >= 1, got {tile_grid_size}."
            )

    def clear_cache(self) -> None:
        """
        Discard all cached CLAHE objects.

        Call this if you want to free the associated OpenCV memory, or
        if you need to force recreation of CLAHE objects (e.g. after a
        resolution change).
        """
        self._clahe_cache.clear()
        logger.debug("ContrastEnhancer: CLAHE cache cleared.")
