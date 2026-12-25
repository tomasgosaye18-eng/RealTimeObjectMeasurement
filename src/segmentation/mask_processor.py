"""
segmentation.mask_processor
-----------------------------
Binary mask validation, normalisation, and statistics.

MaskProcessor is responsible only for working with binary masks produced
by the thresholding and morphological stages.  It does **not** extract
contours, compute object dimensions, or perform any measurement — those
belong to future phases.

Responsibilities
----------------
- Validate that an ndarray is a structurally correct binary mask.
- Convert compatible non-binary masks into strict binary format (0/255).
- Compute basic foreground statistics (pixel count, percentage).
- Verify dimensional compatibility against a reference image.

Usage
-----
    from src.segmentation.mask_processor import MaskProcessor

    mp = MaskProcessor()

    if mp.validate_mask(mask):
        norm    = mp.normalize_mask(mask)
        stats   = mp.get_mask_statistics(norm)
        print(stats["foreground_percent"])
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from src.segmentation.exceptions import InvalidImageError, InvalidMaskError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_base_image(
    image: Optional[np.ndarray], name: str = "image"
) -> None:
    """Raise InvalidImageError when *image* is not a usable uint8 ndarray."""
    if image is None:
        raise InvalidImageError(f"{name} must not be None.")
    if not isinstance(image, np.ndarray):
        raise InvalidImageError(
            f"{name} must be a numpy.ndarray, got {type(image).__name__}."
        )
    if image.size == 0:
        raise InvalidImageError(f"{name} is empty (zero elements).")
    if image.dtype != np.uint8:
        raise InvalidImageError(
            f"{name} must have dtype uint8, got {image.dtype}."
        )


# ---------------------------------------------------------------------------
# MaskProcessor
# ---------------------------------------------------------------------------

class MaskProcessor:
    """
    Validate, normalise, and analyse binary segmentation masks.

    A *binary mask* as defined here is a 2-D uint8 ndarray whose pixels
    contain only the values 0 (background) or 255 (foreground).

    This class does **not** extract contours and does **not** calculate
    object dimensions — those operations belong to Phase 5 and beyond.

    Usage
    -----
        mp    = MaskProcessor()
        valid = mp.validate_mask(raw_mask)      # bool
        norm  = mp.normalize_mask(raw_mask)     # strict 0/255 binary
        stats = mp.get_mask_statistics(norm)    # dict with pixel counts
    """

    def __init__(self) -> None:
        logger.debug("MaskProcessor initialised.")

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_mask(
        self,
        mask: Optional[np.ndarray],
        reference_shape: Optional[Tuple[int, int]] = None,
        raise_on_failure: bool = False,
    ) -> bool:
        """
        Check whether *mask* is a valid binary segmentation mask.

        A mask is considered valid when:

        1. It is a non-None, non-empty uint8 numpy ndarray.
        2. It is 2-D (single channel).
        3. It contains only pixel values 0 and 255 (strict binary).
        4. If ``reference_shape`` is provided, the mask's ``(H, W)``
           matches it exactly.

        Parameters
        ----------
        mask:
            The mask to validate.
        reference_shape:
            Optional ``(height, width)`` that the mask must match.
        raise_on_failure:
            When ``True`` an ``InvalidMaskError`` is raised instead of
            returning ``False``.  Default: ``False``.

        Returns
        -------
        bool
            ``True`` if all checks pass, ``False`` otherwise (unless
            ``raise_on_failure=True``).
        """
        def _fail(reason: str) -> bool:
            logger.debug("validate_mask: FAILED — %s", reason)
            if raise_on_failure:
                raise InvalidMaskError(reason)
            return False

        # 1. Structural checks
        if mask is None:
            return _fail("mask must not be None.")
        if not isinstance(mask, np.ndarray):
            return _fail(
                f"mask must be a numpy.ndarray, got {type(mask).__name__}."
            )
        if mask.size == 0:
            return _fail("mask is empty (zero elements).")
        if mask.dtype != np.uint8:
            return _fail(
                f"mask must have dtype uint8, got {mask.dtype}."
            )

        # 2. Dimension check — masks must be 2-D (single channel)
        if mask.ndim != 2:
            return _fail(
                f"mask must be 2-D (single channel), got {mask.ndim}-D."
            )

        # 3. Binary pixel value check
        unique_vals = np.unique(mask)
        invalid_vals = set(unique_vals.tolist()) - {0, 255}
        if invalid_vals:
            return _fail(
                f"mask contains non-binary pixel values: {sorted(invalid_vals)}. "
                f"Expected only 0 and 255."
            )

        # 4. Reference shape compatibility
        if reference_shape is not None:
            if mask.shape != reference_shape[:2]:
                return _fail(
                    f"mask shape {mask.shape} does not match reference "
                    f"shape {reference_shape[:2]}."
                )

        logger.debug("validate_mask: PASSED — shape=%s", mask.shape)
        return True

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    def normalize_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Convert a compatible mask to strict binary format (values 0 or 255).

        Accepts:
        - Masks already in {0, 255} — returned as a copy.
        - Masks with arbitrary non-zero values (e.g. {0, 1} from some
          thresholding pipelines) — non-zero pixels are mapped to 255.
        - Single-channel float32 or float64 masks with values in [0, 1]
          — scaled to [0, 255] uint8 first, then binarised.

        Parameters
        ----------
        mask:
            Input mask ndarray.  Must be 2-D.  dtype must be uint8,
            float32, or float64.

        Returns
        -------
        np.ndarray
            Strict binary mask: 2-D uint8, only 0 and 255 values.

        Raises
        ------
        InvalidImageError
            If *mask* is None, not an ndarray, empty, or not 2-D.
        InvalidMaskError
            If *mask* dtype is not supported (not uint8, float32, or
            float64).
        """
        if mask is None:
            raise InvalidImageError("mask must not be None.")
        if not isinstance(mask, np.ndarray):
            raise InvalidImageError(
                f"mask must be a numpy.ndarray, got {type(mask).__name__}."
            )
        if mask.size == 0:
            raise InvalidImageError("mask is empty (zero elements).")
        if mask.ndim != 2:
            raise InvalidImageError(
                f"mask must be 2-D (single channel), got {mask.ndim}-D."
            )

        # --- dtype handling -----------------------------------------------
        if mask.dtype in (np.float32, np.float64):
            # Assume values in [0, 1]; scale to [0, 255]
            scaled = (mask * 255).clip(0, 255).astype(np.uint8)
            work = scaled
        elif mask.dtype == np.uint8:
            work = mask
        else:
            raise InvalidMaskError(
                f"normalize_mask: unsupported dtype {mask.dtype}.  "
                f"Supported: uint8, float32, float64."
            )

        # Map: 0 → 0, any non-zero → 255
        _, binary = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY)

        logger.debug(
            "normalize_mask: input_dtype=%s → binary shape=%s",
            mask.dtype, binary.shape,
        )
        return binary

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_mask_statistics(self, mask: np.ndarray) -> Dict[str, Any]:
        """
        Compute basic pixel-level statistics for a binary mask.

        Parameters
        ----------
        mask:
            A 2-D uint8 binary mask (values 0 or 255).  For best
            results, run ``normalize_mask`` first.

        Returns
        -------
        dict
            Keys:

            ``total_pixels``
                Total number of pixels in the mask.
            ``foreground_pixels``
                Number of pixels with value 255 (white / foreground).
            ``background_pixels``
                Number of pixels with value 0 (black / background).
            ``foreground_percent``
                Percentage of pixels that are foreground, rounded to
                two decimal places.
            ``background_percent``
                Percentage of pixels that are background.
            ``height``
                Mask height in pixels.
            ``width``
                Mask width in pixels.
            ``is_empty``
                ``True`` when there are zero foreground pixels.

        Raises
        ------
        InvalidImageError
            If *mask* fails basic structural validation.
        """
        _validate_base_image(mask, "mask")
        if mask.ndim != 2:
            raise InvalidImageError(
                f"mask must be 2-D (single channel), got {mask.ndim}-D."
            )

        total = int(mask.size)
        foreground = int(np.count_nonzero(mask))
        background = total - foreground
        fg_pct = round((foreground / total) * 100.0, 2) if total > 0 else 0.0
        bg_pct = round(100.0 - fg_pct, 2)

        stats: Dict[str, Any] = {
            "total_pixels":       total,
            "foreground_pixels":  foreground,
            "background_pixels":  background,
            "foreground_percent": fg_pct,
            "background_percent": bg_pct,
            "height":             mask.shape[0],
            "width":              mask.shape[1],
            "is_empty":           foreground == 0,
        }

        logger.debug(
            "get_mask_statistics: total=%d fg=%d (%.1f%%) bg=%d",
            total, foreground, fg_pct, background,
        )
        return stats

    # ------------------------------------------------------------------
    # Dimension utilities
    # ------------------------------------------------------------------

    def check_dimensions_match(
        self,
        mask: np.ndarray,
        reference: np.ndarray,
    ) -> bool:
        """
        Return ``True`` when *mask* and *reference* have the same H × W.

        Parameters
        ----------
        mask:
            A 2-D uint8 mask ndarray.
        reference:
            A 2-D or 3-D uint8 image ndarray to compare against.

        Returns
        -------
        bool
            ``True`` when ``mask.shape[:2] == reference.shape[:2]``.

        Raises
        ------
        InvalidImageError
            If either argument fails basic structural validation.
        """
        _validate_base_image(mask, "mask")
        _validate_base_image(reference, "reference")

        match = mask.shape[:2] == reference.shape[:2]
        if not match:
            logger.debug(
                "check_dimensions_match: MISMATCH — mask=%s reference=%s",
                mask.shape[:2], reference.shape[:2],
            )
        return match

    def __repr__(self) -> str:
        return "MaskProcessor()"
