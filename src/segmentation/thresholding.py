"""
segmentation.thresholding
--------------------------
Image thresholding operations for the segmentation pipeline.

ThresholdingProcessor wraps OpenCV thresholding functions with consistent
parameter validation, logging, and a contract that the input image is
never mutated.

Supported operations
--------------------
- Binary thresholding  (cv2.threshold) with all five OpenCV type flags.
- Adaptive thresholding (cv2.adaptiveThreshold) — mean and Gaussian.
- Otsu automatic thresholding (cv2.THRESH_OTSU + cv2.threshold).

All methods accept **grayscale** uint8 images (2-D ndarray).
Color images (3-D) are accepted but automatically converted to grayscale
before processing; a debug log message is emitted when this occurs.

Usage
-----
    from src.segmentation.thresholding import ThresholdingProcessor
    from src.segmentation.segmentation_config import SegmentationConfig

    cfg = SegmentationConfig()
    tp  = ThresholdingProcessor(cfg)

    binary   = tp.binary_threshold(gray_image)
    adaptive = tp.adaptive_threshold(gray_image)
    otsu_img, otsu_val = tp.otsu_threshold(gray_image)
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from src.segmentation.exceptions import InvalidImageError, InvalidThresholdError
from src.segmentation.segmentation_config import SegmentationConfig, _validate_block_size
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


def _ensure_grayscale(image: np.ndarray, context: str) -> np.ndarray:
    """
    Return a grayscale version of *image*.

    If *image* is already 2-D (grayscale) it is returned unchanged.
    If it is 3-D (color) it is converted to grayscale automatically
    and a debug log entry is emitted.

    Parameters
    ----------
    image:
        uint8 ndarray, 2-D or 3-D.
    context:
        A short label used in the log message, e.g. ``"binary_threshold"``.

    Returns
    -------
    np.ndarray
        2-D uint8 grayscale ndarray.
    """
    if image.ndim == 2:
        return image
    logger.debug(
        "%s: received 3-channel image — converting to grayscale automatically.",
        context,
    )
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# ThresholdingProcessor
# ---------------------------------------------------------------------------

class ThresholdingProcessor:
    """
    Apply thresholding operations to grayscale images.

    One instance should be created per pipeline run and reused across
    frames.  The active SegmentationConfig drives default parameter
    selection; individual methods also accept call-level overrides.

    Parameters
    ----------
    config:
        Segmentation configuration containing thresholding parameters.
        When omitted, a default SegmentationConfig is used.

    Attributes
    ----------
    _config : SegmentationConfig
        Active configuration.
    """

    def __init__(self, config: Optional[SegmentationConfig] = None) -> None:
        self._config: SegmentationConfig = config or SegmentationConfig()
        logger.debug(
            "ThresholdingProcessor initialised — config: %s", self._config
        )

    # ------------------------------------------------------------------
    # Configuration management
    # ------------------------------------------------------------------

    @property
    def config(self) -> SegmentationConfig:
        """Return the active segmentation configuration."""
        return self._config

    def update_config(self, config: SegmentationConfig) -> None:
        """Replace the active configuration."""
        self._config = config
        logger.info("ThresholdingProcessor config updated: %s", config)

    # ------------------------------------------------------------------
    # Binary thresholding
    # ------------------------------------------------------------------

    def binary_threshold(
        self,
        image: np.ndarray,
        threshold_value: Optional[int] = None,
        max_value: Optional[int] = None,
        threshold_type: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply a fixed-value binary threshold to *image*.

        Wraps ``cv2.threshold()`` with parameter validation.  Supports
        all five standard OpenCV threshold type flags:

        - ``cv2.THRESH_BINARY``      — pixels above threshold → max_value
        - ``cv2.THRESH_BINARY_INV``  — inverted binary
        - ``cv2.THRESH_TRUNC``       — pixels above threshold → threshold
        - ``cv2.THRESH_TOZERO``      — pixels below threshold → 0
        - ``cv2.THRESH_TOZERO_INV``  — inverted to-zero

        Parameters
        ----------
        image:
            Input uint8 ndarray.  Color images are converted to
            grayscale automatically.
        threshold_value:
            Pixel intensity threshold [0, 255].  Defaults to
            ``config.threshold_value``.
        max_value:
            Maximum output pixel value [1, 255].  Defaults to
            ``config.threshold_max_value``.
        threshold_type:
            One of the OpenCV ``THRESH_*`` constants.  Defaults to
            ``config.threshold_type``.

        Returns
        -------
        np.ndarray
            Binary (or truncated/to-zero) image, same spatial size as
            input, dtype uint8.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        InvalidThresholdError
            If threshold parameters are out of range.
        """
        _validate_image(image)
        gray = _ensure_grayscale(image, "binary_threshold")

        t_val = threshold_value if threshold_value is not None else self._config.threshold_value
        m_val = max_value if max_value is not None else self._config.threshold_max_value
        t_type = threshold_type if threshold_type is not None else self._config.threshold_type

        # Validate parameters
        if not (0 <= t_val <= 255):
            raise InvalidThresholdError(
                f"threshold_value must be in [0, 255], got {t_val}."
            )
        if not (1 <= m_val <= 255):
            raise InvalidThresholdError(
                f"max_value must be in [1, 255], got {m_val}."
            )

        _, result = cv2.threshold(gray, t_val, m_val, t_type)

        logger.debug(
            "binary_threshold: type=%d thresh=%d max=%d → shape=%s",
            t_type, t_val, m_val, result.shape,
        )
        return result

    # ------------------------------------------------------------------
    # Adaptive thresholding
    # ------------------------------------------------------------------

    def adaptive_threshold(
        self,
        image: np.ndarray,
        max_value: Optional[int] = None,
        adaptive_method: Optional[int] = None,
        threshold_type: Optional[int] = None,
        block_size: Optional[int] = None,
        c: Optional[float] = None,
    ) -> np.ndarray:
        """
        Apply adaptive thresholding to *image*.

        Wraps ``cv2.adaptiveThreshold()``.  Supports:

        - ``cv2.ADAPTIVE_THRESH_MEAN_C``     — neighbourhood mean.
        - ``cv2.ADAPTIVE_THRESH_GAUSSIAN_C`` — Gaussian-weighted mean.

        Parameters
        ----------
        image:
            Input uint8 ndarray.  Color images are converted to
            grayscale automatically.
        max_value:
            Maximum output pixel value.  Defaults to
            ``config.adaptive_max_value``.
        adaptive_method:
            Adaptive algorithm constant.  Defaults to
            ``config.adaptive_method``.
        threshold_type:
            Output binary type (THRESH_BINARY or THRESH_BINARY_INV).
            Defaults to ``config.adaptive_threshold_type``.
        block_size:
            Size of the neighbourhood used to compute the threshold.
            Must be a positive odd integer > 1.  Defaults to
            ``config.adaptive_block_size``.
        c:
            Constant subtracted from the mean.  Defaults to
            ``config.adaptive_c``.

        Returns
        -------
        np.ndarray
            Binary image, same spatial size as input, dtype uint8.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        InvalidThresholdError
            If block_size is invalid or other parameters are out of range.
        """
        _validate_image(image)
        gray = _ensure_grayscale(image, "adaptive_threshold")

        m_val  = max_value       if max_value       is not None else self._config.adaptive_max_value
        method = adaptive_method if adaptive_method is not None else self._config.adaptive_method
        t_type = threshold_type  if threshold_type  is not None else self._config.adaptive_threshold_type
        b_size = block_size      if block_size      is not None else self._config.adaptive_block_size
        c_val  = c               if c               is not None else self._config.adaptive_c

        # Validate block size (must be odd and > 1)
        _validate_block_size(b_size, "block_size")

        result = cv2.adaptiveThreshold(
            gray,
            m_val,
            method,
            t_type,
            b_size,
            c_val,
        )

        method_name = (
            "MEAN" if method == cv2.ADAPTIVE_THRESH_MEAN_C else "GAUSSIAN"
        )
        logger.debug(
            "adaptive_threshold: method=%s block=%d C=%.1f → shape=%s",
            method_name, b_size, c_val, result.shape,
        )
        return result

    def adaptive_mean_threshold(
        self,
        image: np.ndarray,
        block_size: Optional[int] = None,
        c: Optional[float] = None,
    ) -> np.ndarray:
        """
        Convenience wrapper — adaptive thresholding using the mean method.

        Parameters
        ----------
        image:
            Input uint8 ndarray.
        block_size:
            Neighbourhood size.  Must be a positive odd integer > 1.
            Defaults to ``config.adaptive_block_size``.
        c:
            Constant subtracted from the mean.  Defaults to
            ``config.adaptive_c``.

        Returns
        -------
        np.ndarray
            Binary image, dtype uint8.
        """
        return self.adaptive_threshold(
            image,
            adaptive_method=cv2.ADAPTIVE_THRESH_MEAN_C,
            block_size=block_size,
            c=c,
        )

    def adaptive_gaussian_threshold(
        self,
        image: np.ndarray,
        block_size: Optional[int] = None,
        c: Optional[float] = None,
    ) -> np.ndarray:
        """
        Convenience wrapper — adaptive thresholding using the Gaussian method.

        Parameters
        ----------
        image:
            Input uint8 ndarray.
        block_size:
            Neighbourhood size.  Must be a positive odd integer > 1.
            Defaults to ``config.adaptive_block_size``.
        c:
            Constant subtracted from the weighted mean.  Defaults to
            ``config.adaptive_c``.

        Returns
        -------
        np.ndarray
            Binary image, dtype uint8.
        """
        return self.adaptive_threshold(
            image,
            adaptive_method=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            block_size=block_size,
            c=c,
        )

    # ------------------------------------------------------------------
    # Otsu thresholding
    # ------------------------------------------------------------------

    def otsu_threshold(
        self,
        image: np.ndarray,
        max_value: Optional[int] = None,
    ) -> Tuple[np.ndarray, float]:
        """
        Apply Otsu automatic thresholding to *image*.

        Otsu's method analyses the image histogram to find the optimal
        threshold value that maximises inter-class variance between
        foreground and background.  No manual threshold value is needed.

        Uses ``cv2.threshold(image, 0, max_value,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU)``.

        Parameters
        ----------
        image:
            Input uint8 ndarray.  Must be grayscale (2-D) or will be
            converted to grayscale automatically.  Otsu works best on
            bi-modal histograms.
        max_value:
            Maximum output pixel value.  Defaults to
            ``config.threshold_max_value``.

        Returns
        -------
        result : np.ndarray
            Binary image, same spatial size as input, dtype uint8.
        otsu_threshold : float
            The threshold value automatically calculated by Otsu's
            algorithm.  Useful for diagnostics and logging.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        """
        _validate_image(image)
        gray = _ensure_grayscale(image, "otsu_threshold")

        m_val = max_value if max_value is not None else self._config.threshold_max_value

        otsu_val, result = cv2.threshold(
            gray,
            0,
            m_val,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        )

        logger.debug(
            "otsu_threshold: calculated_threshold=%.1f max=%d → shape=%s",
            otsu_val, m_val, result.shape,
        )
        return result, float(otsu_val)

    def __repr__(self) -> str:
        return f"ThresholdingProcessor(config={self._config!r})"
