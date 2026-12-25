"""
segmentation.edge_detector
---------------------------
Edge detection operations for the segmentation pipeline.

EdgeDetector wraps OpenCV edge detection functions with consistent
parameter validation, automatic grayscale conversion, logging, and a
contract that the input image is never mutated.

Supported operations
--------------------
- Canny edge detection  (primary, mandatory for the main pipeline).
- Sobel edge detection  (optional, for comparison and diagnostics only).

Both accept grayscale **or** BGR uint8 images.  Color inputs are
converted to grayscale automatically before processing.

Usage
-----
    from src.segmentation.edge_detector import EdgeDetector
    from src.segmentation.segmentation_config import SegmentationConfig

    cfg = SegmentationConfig()
    ed  = EdgeDetector(cfg)

    # Primary path
    edge_map = ed.detect_canny_edges(gray_image)

    # Optional Sobel comparison
    sobel_map = ed.detect_sobel_edges(gray_image)
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from src.segmentation.exceptions import (
    EdgeDetectionError,
    InvalidImageError,
    InvalidThresholdError,
)
from src.segmentation.segmentation_config import (
    SegmentationConfig,
    VALID_CANNY_APERTURES,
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


def _ensure_grayscale(image: np.ndarray, context: str) -> np.ndarray:
    """
    Return a grayscale copy of *image*.

    If *image* is already 2-D (grayscale) it is returned as-is.
    A 3-D (color) image is converted to grayscale via BGR2GRAY and a
    debug log entry is emitted.

    Parameters
    ----------
    image:
        uint8 ndarray, 2-D or 3-D.
    context:
        Short label used in the log message.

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
# EdgeDetector
# ---------------------------------------------------------------------------

class EdgeDetector:
    """
    Detect edges in images using Canny and optional Sobel operators.

    One instance should be created per pipeline run and reused across
    frames.  Parameters default to the values in the supplied
    ``SegmentationConfig``; each method also accepts per-call overrides.

    Parameters
    ----------
    config:
        Segmentation configuration containing Canny parameters.
        When omitted, a default SegmentationConfig is used.

    Notes
    -----
    - Canny edge detection is the **primary** method for the main
      segmentation pipeline.
    - Sobel edge detection is **optional** and provided for academic
      comparison only.  It is not called by SegmentationEngine unless
      explicitly requested.
    - The input image is **never mutated** by any method.
    """

    def __init__(self, config: Optional[SegmentationConfig] = None) -> None:
        self._config: SegmentationConfig = config or SegmentationConfig()
        logger.debug(
            "EdgeDetector initialised — config: %s", self._config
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
        logger.info("EdgeDetector config updated: %s", config)

    # ------------------------------------------------------------------
    # Canny edge detection  (primary)
    # ------------------------------------------------------------------

    def detect_canny_edges(
        self,
        image: np.ndarray,
        lower_threshold: Optional[int] = None,
        upper_threshold: Optional[int] = None,
        aperture_size: Optional[int] = None,
        l2_gradient: Optional[bool] = None,
    ) -> np.ndarray:
        """
        Detect edges using the Canny multi-stage algorithm.

        Wraps ``cv2.Canny()``.  Applies Gaussian smoothing internally
        (via the Sobel aperture), non-maximum suppression, and
        hysteresis thresholding.

        Parameters
        ----------
        image:
            Input uint8 ndarray (grayscale or BGR).  Color images are
            converted to grayscale automatically.
        lower_threshold:
            Lower bound for hysteresis thresholding [0, upper).
            Defaults to ``config.canny_lower``.
        upper_threshold:
            Upper bound for hysteresis thresholding.  Must be strictly
            greater than ``lower_threshold``.
            Defaults to ``config.canny_upper``.
        aperture_size:
            Sobel kernel aperture: 3, 5, or 7.
            Defaults to ``config.canny_aperture``.
        l2_gradient:
            When True, uses the L2 norm to compute gradient magnitude
            (more accurate, slightly slower).  When False, uses the L1
            approximation.  Defaults to ``config.canny_l2_gradient``.

        Returns
        -------
        np.ndarray
            Binary edge map — same spatial dimensions as the input,
            dtype uint8.  Edge pixels are 255; non-edge pixels are 0.

        Raises
        ------
        InvalidImageError
            If *image* fails structural validation.
        InvalidThresholdError
            If upper_threshold <= lower_threshold, or either value is
            negative.
        EdgeDetectionError
            If OpenCV returns an unexpected result.
        """
        _validate_image(image)
        gray = _ensure_grayscale(image, "detect_canny_edges")

        lo  = lower_threshold if lower_threshold is not None else self._config.canny_lower
        hi  = upper_threshold if upper_threshold is not None else self._config.canny_upper
        ap  = aperture_size   if aperture_size   is not None else self._config.canny_aperture
        l2g = l2_gradient     if l2_gradient     is not None else self._config.canny_l2_gradient

        # --- parameter validation -----------------------------------------
        if lo < 0:
            raise InvalidThresholdError(
                f"lower_threshold must be >= 0, got {lo}."
            )
        if hi <= lo:
            raise InvalidThresholdError(
                f"upper_threshold ({hi}) must be strictly greater than "
                f"lower_threshold ({lo})."
            )
        if ap not in VALID_CANNY_APERTURES:
            raise InvalidThresholdError(
                f"aperture_size must be 3, 5, or 7 — got {ap}."
            )

        edge_map = cv2.Canny(
            gray,
            threshold1=lo,
            threshold2=hi,
            apertureSize=ap,
            L2gradient=l2g,
        )

        if edge_map is None or edge_map.shape != gray.shape:
            raise EdgeDetectionError(
                "cv2.Canny returned an unexpected result."
            )

        edge_pixels = int(np.count_nonzero(edge_map))
        logger.debug(
            "detect_canny_edges: lo=%d hi=%d ap=%d l2=%s "
            "→ shape=%s edge_pixels=%d",
            lo, hi, ap, l2g, edge_map.shape, edge_pixels,
        )
        return edge_map

    # ------------------------------------------------------------------
    # Sobel edge detection  (optional / comparison only)
    # ------------------------------------------------------------------

    def detect_sobel_edges(
        self,
        image: np.ndarray,
        ksize: int = 3,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Detect edges using the Sobel gradient operator.

        Computes the X and Y Sobel derivatives, then combines them as
        the magnitude: ``|Gx| + |Gy|`` (L1 approximation).

        This method is **optional** and provided for academic comparison
        against Canny.  It is not part of the primary segmentation
        pipeline and is not called by ``SegmentationEngine`` unless
        explicitly requested.

        Parameters
        ----------
        image:
            Input uint8 ndarray (grayscale or BGR).
        ksize:
            Sobel kernel size: 1, 3, 5, or 7.  Default: 3.
        normalize:
            When True (default), the combined gradient is normalised
            to the [0, 255] range before returning.  When False, raw
            gradient magnitudes are returned (may contain values > 255
            before casting to uint8).

        Returns
        -------
        np.ndarray
            Gradient magnitude image, same spatial dimensions as input,
            dtype uint8.

        Raises
        ------
        InvalidImageError
            If *image* fails structural validation.
        """
        _validate_image(image)
        gray = _ensure_grayscale(image, "detect_sobel_edges")

        # Compute Sobel in X and Y using 16-bit signed intermediates to
        # avoid overflow before the magnitude combination.
        sobel_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=ksize)
        sobel_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=ksize)

        # Magnitude — L1 approximation: |Gx| + |Gy|
        abs_x = cv2.convertScaleAbs(sobel_x)
        abs_y = cv2.convertScaleAbs(sobel_y)
        magnitude = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)

        if normalize:
            # Stretch to full [0, 255] range if any variation exists
            min_val, max_val = magnitude.min(), magnitude.max()
            if max_val > min_val:
                magnitude = cv2.normalize(
                    magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
                )

        logger.debug(
            "detect_sobel_edges: ksize=%d normalize=%s → shape=%s",
            ksize, normalize, magnitude.shape,
        )
        return magnitude

    # ------------------------------------------------------------------
    # Convenience: combined Canny + Sobel for side-by-side comparison
    # ------------------------------------------------------------------

    def detect_all_edges(
        self,
        image: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run both Canny and Sobel edge detection and return both maps.

        Useful for the segmentation visualizer to build a side-by-side
        comparison panel without calling each method separately.

        Parameters
        ----------
        image:
            Input uint8 ndarray (grayscale or BGR).

        Returns
        -------
        canny_map : np.ndarray
            Binary Canny edge map (uint8, values 0 or 255).
        sobel_map : np.ndarray
            Sobel gradient magnitude (uint8, normalised to [0, 255]).
        """
        canny_map = self.detect_canny_edges(image)
        sobel_map = self.detect_sobel_edges(image)
        return canny_map, sobel_map

    def __repr__(self) -> str:
        return f"EdgeDetector(config={self._config!r})"
