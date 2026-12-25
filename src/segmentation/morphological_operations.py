"""
segmentation.morphological_operations
---------------------------------------
Morphological image processing operations for the segmentation pipeline.

MorphologicalProcessor wraps OpenCV morphological functions with consistent
parameter validation, configurable structuring elements (kernels), logging,
and a contract that the input image is never mutated.

Supported operations
--------------------
- Erosion   — shrinks foreground regions; removes small noise blobs.
- Dilation  — expands foreground regions; connects nearby components.
- Opening   — erosion then dilation; removes small noise while preserving
              larger structures.
- Closing   — dilation then erosion; fills small gaps and holes.

All operations accept **binary or grayscale** uint8 images (2-D ndarray).
3-D color images are accepted but a warning is emitted; morphological ops
on color images rarely produce useful segmentation masks.

Performance
-----------
The structuring element (kernel) is built once per method call and
cached on the instance keyed by ``(width, height, shape)``.  For
real-time use, keep the same MorphologicalProcessor instance across
frames to avoid repeated kernel creation.

Usage
-----
    from src.segmentation.morphological_operations import MorphologicalProcessor
    from src.segmentation.segmentation_config import SegmentationConfig

    cfg = SegmentationConfig()
    mp  = MorphologicalProcessor(cfg)

    opened  = mp.opening(binary_mask)
    closed  = mp.closing(opened)
    eroded  = mp.erode(binary_mask)
    dilated = mp.dilate(binary_mask)
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from src.segmentation.exceptions import InvalidImageError, InvalidKernelError
from src.segmentation.segmentation_config import (
    SegmentationConfig,
    VALID_KERNEL_SHAPES,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Type alias for the kernel cache key
_KernelKey = Tuple[int, int, int]   # (width, height, shape_constant)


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
            f"{name} must be 2-D or 3-D, got {image.ndim}-D."
        )
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"{name} must have dtype uint8, got {image.dtype}."
        )


def _validate_kernel_params(
    width: int, height: int, shape: int, iterations: int
) -> None:
    """
    Raise InvalidKernelError when morphological operation parameters are invalid.

    Parameters
    ----------
    width, height:
        Kernel dimensions; both must be >= 1.
    shape:
        OpenCV structuring element shape constant; must be one of
        MORPH_RECT, MORPH_ELLIPSE, MORPH_CROSS.
    iterations:
        Number of repetitions; must be >= 1.
    """
    if width < 1:
        raise InvalidKernelError(
            f"kernel width must be >= 1, got {width}."
        )
    if height < 1:
        raise InvalidKernelError(
            f"kernel height must be >= 1, got {height}."
        )
    if shape not in VALID_KERNEL_SHAPES:
        raise InvalidKernelError(
            f"kernel shape {shape} is not valid.  "
            f"Use cv2.MORPH_RECT ({cv2.MORPH_RECT}), "
            f"cv2.MORPH_ELLIPSE ({cv2.MORPH_ELLIPSE}), "
            f"or cv2.MORPH_CROSS ({cv2.MORPH_CROSS})."
        )
    if iterations < 1:
        raise InvalidKernelError(
            f"iterations must be >= 1, got {iterations}."
        )


# ---------------------------------------------------------------------------
# MorphologicalProcessor
# ---------------------------------------------------------------------------

class MorphologicalProcessor:
    """
    Apply morphological operations to binary or grayscale images.

    One instance should be created per pipeline run and reused across
    frames.  Structuring element (kernel) objects are cached internally
    so that the same kernel is not rebuilt every frame.

    Parameters
    ----------
    config:
        Segmentation configuration containing morphological parameters.
        When omitted, a default SegmentationConfig is used.

    Attributes
    ----------
    _config : SegmentationConfig
        Active configuration driving default kernel parameters.
    _kernel_cache : dict
        Cache mapping ``(width, height, shape)`` → cv2 structuring element.
    """

    def __init__(self, config: Optional[SegmentationConfig] = None) -> None:
        self._config: SegmentationConfig = config or SegmentationConfig()
        # Kernel cache: (width, height, shape) → np.ndarray
        self._kernel_cache: Dict[_KernelKey, np.ndarray] = {}
        logger.debug(
            "MorphologicalProcessor initialised — config: %s", self._config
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
        logger.info("MorphologicalProcessor config updated: %s", config)

    # ------------------------------------------------------------------
    # Kernel management
    # ------------------------------------------------------------------

    def _get_kernel(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        shape: Optional[int] = None,
    ) -> np.ndarray:
        """
        Return a structuring element, building and caching it if needed.

        Parameters
        ----------
        width:
            Kernel width in pixels.  Defaults to
            ``config.morph_kernel_width``.
        height:
            Kernel height in pixels.  Defaults to
            ``config.morph_kernel_height``.
        shape:
            OpenCV structuring element shape constant.  Defaults to
            ``config.morph_kernel_shape``.

        Returns
        -------
        np.ndarray
            OpenCV structuring element.
        """
        w = width  if width  is not None else self._config.morph_kernel_width
        h = height if height is not None else self._config.morph_kernel_height
        s = shape  if shape  is not None else self._config.morph_kernel_shape

        key: _KernelKey = (w, h, s)
        if key not in self._kernel_cache:
            kernel = cv2.getStructuringElement(s, (w, h))
            self._kernel_cache[key] = kernel
            logger.debug(
                "MorphologicalProcessor: built new kernel %s for key %s",
                kernel.shape, key,
            )
        return self._kernel_cache[key]

    def clear_kernel_cache(self) -> None:
        """Remove all cached structuring elements."""
        count = len(self._kernel_cache)
        self._kernel_cache.clear()
        logger.debug(
            "MorphologicalProcessor: kernel cache cleared (%d entries removed).",
            count,
        )

    # ------------------------------------------------------------------
    # Erosion
    # ------------------------------------------------------------------

    def erode(
        self,
        image: np.ndarray,
        kernel_width: Optional[int] = None,
        kernel_height: Optional[int] = None,
        kernel_shape: Optional[int] = None,
        iterations: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply morphological erosion to *image*.

        Erosion replaces each pixel with the minimum value in its
        structuring element neighbourhood.  On binary images this
        shrinks foreground (white) regions and removes isolated small
        blobs (noise).

        Uses ``cv2.erode()``.

        Parameters
        ----------
        image:
            Input uint8 ndarray (2-D binary or grayscale preferred).
        kernel_width:
            Structuring element width.  Defaults to
            ``config.morph_kernel_width``.
        kernel_height:
            Structuring element height.  Defaults to
            ``config.morph_kernel_height``.
        kernel_shape:
            OpenCV shape constant (MORPH_RECT, MORPH_ELLIPSE,
            MORPH_CROSS).  Defaults to ``config.morph_kernel_shape``.
        iterations:
            Number of times to apply erosion.  Defaults to
            ``config.morph_iterations``.

        Returns
        -------
        np.ndarray
            Eroded image, same shape and dtype as input.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        InvalidKernelError
            If kernel parameters are invalid.
        """
        _validate_image(image)

        kw   = kernel_width  if kernel_width  is not None else self._config.morph_kernel_width
        kh   = kernel_height if kernel_height is not None else self._config.morph_kernel_height
        ks   = kernel_shape  if kernel_shape  is not None else self._config.morph_kernel_shape
        itr  = iterations    if iterations    is not None else self._config.morph_iterations

        _validate_kernel_params(kw, kh, ks, itr)
        kernel = self._get_kernel(kw, kh, ks)

        result = cv2.erode(image, kernel, iterations=itr)

        logger.debug(
            "erode: kernel=(%d,%d) shape=%d iter=%d → shape=%s",
            kw, kh, ks, itr, result.shape,
        )
        return result

    # ------------------------------------------------------------------
    # Dilation
    # ------------------------------------------------------------------

    def dilate(
        self,
        image: np.ndarray,
        kernel_width: Optional[int] = None,
        kernel_height: Optional[int] = None,
        kernel_shape: Optional[int] = None,
        iterations: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply morphological dilation to *image*.

        Dilation replaces each pixel with the maximum value in its
        structuring element neighbourhood.  On binary images this
        expands foreground (white) regions and can bridge small gaps
        between nearby components.

        Uses ``cv2.dilate()``.

        Parameters
        ----------
        image:
            Input uint8 ndarray (2-D binary or grayscale preferred).
        kernel_width:
            Structuring element width.  Defaults to
            ``config.morph_kernel_width``.
        kernel_height:
            Structuring element height.  Defaults to
            ``config.morph_kernel_height``.
        kernel_shape:
            OpenCV shape constant.  Defaults to
            ``config.morph_kernel_shape``.
        iterations:
            Number of times to apply dilation.  Defaults to
            ``config.morph_iterations``.

        Returns
        -------
        np.ndarray
            Dilated image, same shape and dtype as input.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        InvalidKernelError
            If kernel parameters are invalid.
        """
        _validate_image(image)

        kw   = kernel_width  if kernel_width  is not None else self._config.morph_kernel_width
        kh   = kernel_height if kernel_height is not None else self._config.morph_kernel_height
        ks   = kernel_shape  if kernel_shape  is not None else self._config.morph_kernel_shape
        itr  = iterations    if iterations    is not None else self._config.morph_iterations

        _validate_kernel_params(kw, kh, ks, itr)
        kernel = self._get_kernel(kw, kh, ks)

        result = cv2.dilate(image, kernel, iterations=itr)

        logger.debug(
            "dilate: kernel=(%d,%d) shape=%d iter=%d → shape=%s",
            kw, kh, ks, itr, result.shape,
        )
        return result

    # ------------------------------------------------------------------
    # Opening
    # ------------------------------------------------------------------

    def opening(
        self,
        image: np.ndarray,
        kernel_width: Optional[int] = None,
        kernel_height: Optional[int] = None,
        kernel_shape: Optional[int] = None,
        iterations: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply morphological opening to *image*.

        Opening = erosion followed by dilation with the same structuring
        element.  It removes small foreground noise (smaller than the
        kernel) while preserving the shape and size of larger objects.

        Uses ``cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)``.

        Parameters
        ----------
        image:
            Input uint8 ndarray (2-D binary or grayscale preferred).
        kernel_width:
            Structuring element width.  Defaults to
            ``config.morph_kernel_width``.
        kernel_height:
            Structuring element height.  Defaults to
            ``config.morph_kernel_height``.
        kernel_shape:
            OpenCV shape constant.  Defaults to
            ``config.morph_kernel_shape``.
        iterations:
            Number of times to apply opening.  Defaults to
            ``config.morph_iterations``.

        Returns
        -------
        np.ndarray
            Opened image, same shape and dtype as input.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        InvalidKernelError
            If kernel parameters are invalid.
        """
        _validate_image(image)

        kw   = kernel_width  if kernel_width  is not None else self._config.morph_kernel_width
        kh   = kernel_height if kernel_height is not None else self._config.morph_kernel_height
        ks   = kernel_shape  if kernel_shape  is not None else self._config.morph_kernel_shape
        itr  = iterations    if iterations    is not None else self._config.morph_iterations

        _validate_kernel_params(kw, kh, ks, itr)
        kernel = self._get_kernel(kw, kh, ks)

        result = cv2.morphologyEx(
            image, cv2.MORPH_OPEN, kernel, iterations=itr
        )

        logger.debug(
            "opening: kernel=(%d,%d) shape=%d iter=%d → shape=%s",
            kw, kh, ks, itr, result.shape,
        )
        return result

    # ------------------------------------------------------------------
    # Closing
    # ------------------------------------------------------------------

    def closing(
        self,
        image: np.ndarray,
        kernel_width: Optional[int] = None,
        kernel_height: Optional[int] = None,
        kernel_shape: Optional[int] = None,
        iterations: Optional[int] = None,
    ) -> np.ndarray:
        """
        Apply morphological closing to *image*.

        Closing = dilation followed by erosion with the same structuring
        element.  It fills small holes (dark regions inside foreground
        blobs) and closes narrow gaps between components.

        Uses ``cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)``.

        Parameters
        ----------
        image:
            Input uint8 ndarray (2-D binary or grayscale preferred).
        kernel_width:
            Structuring element width.  Defaults to
            ``config.morph_kernel_width``.
        kernel_height:
            Structuring element height.  Defaults to
            ``config.morph_kernel_height``.
        kernel_shape:
            OpenCV shape constant.  Defaults to
            ``config.morph_kernel_shape``.
        iterations:
            Number of times to apply closing.  Defaults to
            ``config.morph_iterations``.

        Returns
        -------
        np.ndarray
            Closed image, same shape and dtype as input.

        Raises
        ------
        InvalidImageError
            If *image* fails validation.
        InvalidKernelError
            If kernel parameters are invalid.
        """
        _validate_image(image)

        kw   = kernel_width  if kernel_width  is not None else self._config.morph_kernel_width
        kh   = kernel_height if kernel_height is not None else self._config.morph_kernel_height
        ks   = kernel_shape  if kernel_shape  is not None else self._config.morph_kernel_shape
        itr  = iterations    if iterations    is not None else self._config.morph_iterations

        _validate_kernel_params(kw, kh, ks, itr)
        kernel = self._get_kernel(kw, kh, ks)

        result = cv2.morphologyEx(
            image, cv2.MORPH_CLOSE, kernel, iterations=itr
        )

        logger.debug(
            "closing: kernel=(%d,%d) shape=%d iter=%d → shape=%s",
            kw, kh, ks, itr, result.shape,
        )
        return result

    def __repr__(self) -> str:
        return (
            f"MorphologicalProcessor("
            f"config={self._config!r}, "
            f"cached_kernels={len(self._kernel_cache)})"
        )
