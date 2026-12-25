"""
preprocessing.color_converter
------------------------------
Color space conversion utilities for the preprocessing pipeline.

ColorConverter provides stateless, validated conversion methods between
the color spaces used in this project.  Every method accepts a NumPy
ndarray and returns a new ndarray; the input is never modified in place.

Supported conversions
---------------------
- BGR  → Grayscale   (to_grayscale, bgr source)
- RGB  → Grayscale   (to_grayscale with rgb=True, or rgb_to_grayscale)
- BGR  → RGB         (bgr_to_rgb)
- RGB  → BGR         (rgb_to_bgr)
- Gray → BGR         (grayscale_to_bgr)

All methods raise descriptive exceptions rather than returning None.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from src.preprocessing.exceptions import ColorConversionError, InvalidImageError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Image validation helper (internal)
# ---------------------------------------------------------------------------

def _validate_image(image: Optional[np.ndarray], name: str = "image") -> None:
    """
    Raise InvalidImageError if *image* is not a usable ndarray.

    Parameters
    ----------
    image:
        Value to inspect.
    name:
        Parameter name used in error messages.

    Raises
    ------
    InvalidImageError
        - If *image* is None.
        - If *image* is not a numpy.ndarray.
        - If the array has zero elements.
        - If the array has fewer than 2 or more than 3 dimensions.
        - If the array dtype is not uint8.
    """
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
            f"got {image.ndim}-D array."
        )
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"{name} must have dtype uint8, got {image.dtype}."
        )


# ---------------------------------------------------------------------------
# ColorConverter
# ---------------------------------------------------------------------------

class ColorConverter:
    """
    Stateless color space converter.

    All methods are pure functions: they accept an image, return a new
    array, and leave the original unchanged.

    Usage
    -----
        converter = ColorConverter()
        gray  = converter.to_grayscale(bgr_frame)
        rgb   = converter.bgr_to_rgb(bgr_frame)
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def to_grayscale(
        self,
        image: np.ndarray,
        *,
        source_is_rgb: bool = False,
    ) -> np.ndarray:
        """
        Convert a color image to grayscale.

        Parameters
        ----------
        image:
            Input image.  Must be a uint8 ndarray with shape ``(H, W, 3)``.
        source_is_rgb:
            When ``True`` the input is treated as RGB; when ``False``
            (default) it is treated as BGR (OpenCV native format).

        Returns
        -------
        np.ndarray
            Grayscale image with shape ``(H, W)`` and dtype ``uint8``.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        ColorConversionError
            If the image is already grayscale (2-D) or the conversion
            produces an unexpected result.
        """
        _validate_image(image)

        if image.ndim == 2:
            raise ColorConversionError(
                "to_grayscale received a 2-D (grayscale) image. "
                "No conversion performed."
            )

        if image.shape[2] != 3:
            raise ColorConversionError(
                f"to_grayscale expects a 3-channel image, "
                f"got {image.shape[2]} channels."
            )

        code = cv2.COLOR_RGB2GRAY if source_is_rgb else cv2.COLOR_BGR2GRAY
        label = "RGB" if source_is_rgb else "BGR"
        result = cv2.cvtColor(image, code)

        if result is None or result.ndim != 2:
            raise ColorConversionError(
                f"cv2.cvtColor({label}→Gray) returned an unexpected result."
            )

        logger.debug(
            "to_grayscale: %s → shape=%s dtype=%s",
            label, result.shape, result.dtype,
        )
        return result

    def bgr_to_rgb(self, image: np.ndarray) -> np.ndarray:
        """
        Convert a BGR image to RGB.

        OpenCV reads images in BGR order.  Use this method before passing
        a frame to any library that expects RGB (e.g. Matplotlib).

        Parameters
        ----------
        image:
            Input image with shape ``(H, W, 3)`` and dtype ``uint8``.

        Returns
        -------
        np.ndarray
            RGB image with the same shape and dtype.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        ColorConversionError
            If *image* is not 3-channel or the conversion fails.
        """
        _validate_image(image)
        self._require_color(image, "bgr_to_rgb")

        result = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if result is None or result.shape != image.shape:
            raise ColorConversionError(
                "cv2.cvtColor(BGR→RGB) returned an unexpected result."
            )

        logger.debug("bgr_to_rgb: shape=%s dtype=%s", result.shape, result.dtype)
        return result

    def rgb_to_bgr(self, image: np.ndarray) -> np.ndarray:
        """
        Convert an RGB image to BGR.

        Use this when handing an RGB ndarray to OpenCV, which expects BGR.

        Parameters
        ----------
        image:
            Input image with shape ``(H, W, 3)`` and dtype ``uint8``.

        Returns
        -------
        np.ndarray
            BGR image with the same shape and dtype.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        ColorConversionError
            If *image* is not 3-channel or the conversion fails.
        """
        _validate_image(image)
        self._require_color(image, "rgb_to_bgr")

        result = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if result is None or result.shape != image.shape:
            raise ColorConversionError(
                "cv2.cvtColor(RGB→BGR) returned an unexpected result."
            )

        logger.debug("rgb_to_bgr: shape=%s dtype=%s", result.shape, result.dtype)
        return result

    def grayscale_to_bgr(self, image: np.ndarray) -> np.ndarray:
        """
        Convert a grayscale image to BGR.

        The resulting image has three identical channels so it can be
        composited with or displayed alongside color images.

        Parameters
        ----------
        image:
            Input grayscale image with shape ``(H, W)`` and dtype ``uint8``.

        Returns
        -------
        np.ndarray
            BGR image with shape ``(H, W, 3)`` and dtype ``uint8``.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        ColorConversionError
            If *image* is already a color image or the conversion fails.
        """
        _validate_image(image)

        if image.ndim != 2:
            raise ColorConversionError(
                f"grayscale_to_bgr expects a 2-D grayscale image, "
                f"got {image.ndim}-D array."
            )

        result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        if result is None or result.ndim != 3 or result.shape[2] != 3:
            raise ColorConversionError(
                "cv2.cvtColor(Gray→BGR) returned an unexpected result."
            )

        logger.debug(
            "grayscale_to_bgr: shape=%s dtype=%s", result.shape, result.dtype
        )
        return result

    def rgb_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Convenience wrapper — convert an RGB image to grayscale.

        Equivalent to ``to_grayscale(image, source_is_rgb=True)``.

        Parameters
        ----------
        image:
            Input RGB image with shape ``(H, W, 3)`` and dtype ``uint8``.

        Returns
        -------
        np.ndarray
            Grayscale image with shape ``(H, W)`` and dtype ``uint8``.
        """
        return self.to_grayscale(image, source_is_rgb=True)

    def bgr_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """
        Convenience wrapper — convert a BGR image to grayscale.

        Equivalent to ``to_grayscale(image, source_is_rgb=False)``.

        Parameters
        ----------
        image:
            Input BGR image with shape ``(H, W, 3)`` and dtype ``uint8``.

        Returns
        -------
        np.ndarray
            Grayscale image with shape ``(H, W)`` and dtype ``uint8``.
        """
        return self.to_grayscale(image, source_is_rgb=False)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _require_color(image: np.ndarray, method_name: str) -> None:
        """
        Raise ColorConversionError if *image* is not a 3-channel image.

        Parameters
        ----------
        image:
            Array to check.
        method_name:
            Name of the calling method, used in the error message.
        """
        if image.ndim == 2:
            raise ColorConversionError(
                f"{method_name} requires a 3-channel (color) image, "
                f"but received a 2-D (grayscale) array."
            )
        if image.ndim == 3 and image.shape[2] != 3:
            raise ColorConversionError(
                f"{method_name} requires exactly 3 channels, "
                f"got {image.shape[2]}."
            )
