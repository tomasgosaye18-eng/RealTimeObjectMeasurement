"""
preprocessing.noise_reduction
------------------------------
Noise reduction filters for the preprocessing pipeline.

NoiseReducer wraps OpenCV's Gaussian and median blur functions behind a
validated, well-documented interface.  Both filters preserve important
object boundaries while attenuating high-frequency noise.

Design decisions
----------------
- Each filter is a separate method.  The engine chooses which one to
  call; filters are never applied automatically in combination unless
  the caller explicitly calls both methods.
- Kernel sizes are validated before the OpenCV call so failures are
  surfaced with clear Python exceptions rather than opaque cv2 errors.
- Input images are never modified; every method returns a new array.
- Both grayscale and color images are supported.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from src.preprocessing.exceptions import InvalidImageError, InvalidKernelSizeError
from src.preprocessing.preprocessing_config import (
    DEFAULT_GAUSSIAN_KERNEL_SIZE,
    DEFAULT_GAUSSIAN_SIGMA_X,
    DEFAULT_GAUSSIAN_SIGMA_Y,
    DEFAULT_MEDIAN_KERNEL_SIZE,
    validate_kernel_size,
    validate_kernel_tuple,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_image(image: Optional[np.ndarray], name: str = "image") -> None:
    """
    Raise InvalidImageError when *image* is not a valid uint8 ndarray.

    Parameters
    ----------
    image:
        Value to check.
    name:
        Parameter label for the error message.

    Raises
    ------
    InvalidImageError
        If *image* is None, not an ndarray, empty, wrongly shaped, or
        not dtype uint8.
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
            f"got {image.ndim}-D."
        )
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"{name} must have dtype uint8, got {image.dtype}."
        )


# ---------------------------------------------------------------------------
# NoiseReducer
# ---------------------------------------------------------------------------

class NoiseReducer:
    """
    Apply Gaussian or median blur to reduce image noise.

    Both filters smooth the image to suppress noise while preserving
    large-scale structures relevant to object detection and measurement.

    - **Gaussian blur** is effective against Gaussian noise (sensor
      noise, slight motion blur).  It computes a weighted average of
      neighbouring pixels using a Gaussian kernel.

    - **Median blur** is particularly effective against salt-and-pepper
      (impulse) noise because it replaces each pixel with the median of
      its neighbourhood, discarding extreme values entirely.

    Usage
    -----
        reducer = NoiseReducer()
        smoothed = reducer.gaussian_filter(frame, kernel_size=(5, 5))
        denoised = reducer.median_filter(frame, kernel_size=5)
    """

    # ------------------------------------------------------------------
    # Gaussian filtering
    # ------------------------------------------------------------------

    def gaussian_filter(
        self,
        image: np.ndarray,
        kernel_size: Tuple[int, int] = DEFAULT_GAUSSIAN_KERNEL_SIZE,
        sigma_x: float = DEFAULT_GAUSSIAN_SIGMA_X,
        sigma_y: float = DEFAULT_GAUSSIAN_SIGMA_Y,
    ) -> np.ndarray:
        """
        Apply Gaussian blur to *image*.

        Uses ``cv2.GaussianBlur`` with the supplied kernel size and
        sigma values.  When *sigma_x* is 0.0, OpenCV computes it from
        the kernel size; when *sigma_y* is 0.0 it copies *sigma_x*.

        Parameters
        ----------
        image:
            Input image (grayscale or BGR), dtype uint8.
        kernel_size:
            ``(width, height)`` of the Gaussian kernel.  Both values must
            be odd positive integers.  Default: ``(5, 5)``.
        sigma_x:
            Standard deviation in the X direction.  Pass ``0.0`` to let
            OpenCV derive it from *kernel_size*.  Default: ``0.0``.
        sigma_y:
            Standard deviation in the Y direction.  Pass ``0.0`` to
            mirror *sigma_x*.  Default: ``0.0``.

        Returns
        -------
        np.ndarray
            Blurred image with the same shape and dtype as *image*.

        Raises
        ------
        InvalidImageError
            If *image* fails structural validation.
        InvalidKernelSizeError
            If *kernel_size* does not meet OpenCV requirements.
        InvalidParameterError
            If *sigma_x* or *sigma_y* are negative.
        """
        _validate_image(image)
        validate_kernel_tuple(kernel_size, "kernel_size")

        if sigma_x < 0:
            from src.preprocessing.exceptions import InvalidParameterError
            raise InvalidParameterError(
                f"sigma_x must be >= 0, got {sigma_x}."
            )
        if sigma_y < 0:
            from src.preprocessing.exceptions import InvalidParameterError
            raise InvalidParameterError(
                f"sigma_y must be >= 0, got {sigma_y}."
            )

        ksize = (int(kernel_size[0]), int(kernel_size[1]))
        result = cv2.GaussianBlur(image, ksize, sigmaX=sigma_x, sigmaY=sigma_y)

        logger.debug(
            "gaussian_filter: kernel=%s σx=%.2f σy=%.2f → shape=%s",
            ksize, sigma_x, sigma_y, result.shape,
        )
        return result

    # ------------------------------------------------------------------
    # Median filtering
    # ------------------------------------------------------------------

    def median_filter(
        self,
        image: np.ndarray,
        kernel_size: int = DEFAULT_MEDIAN_KERNEL_SIZE,
    ) -> np.ndarray:
        """
        Apply median blur to *image*.

        Uses ``cv2.medianBlur``.  Median filtering is especially
        effective at removing salt-and-pepper noise while keeping
        edges sharper than Gaussian blur.

        Parameters
        ----------
        image:
            Input image (grayscale or BGR), dtype uint8.
        kernel_size:
            Aperture size.  Must be an odd integer >= 1.
            Default: ``5``.

        Returns
        -------
        np.ndarray
            Denoised image with the same shape and dtype as *image*.

        Raises
        ------
        InvalidImageError
            If *image* fails structural validation.
        InvalidKernelSizeError
            If *kernel_size* is even, negative, or not an integer.
        """
        _validate_image(image)
        validate_kernel_size(kernel_size, "kernel_size")

        result = cv2.medianBlur(image, int(kernel_size))

        logger.debug(
            "median_filter: kernel=%d → shape=%s",
            kernel_size, result.shape,
        )
        return result
