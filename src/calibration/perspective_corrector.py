"""
calibration.perspective_corrector
---------------------------------
Perspective correction via ``cv2.warpPerspective`` (Phase 6).

Given an image and a homography that maps the image plane onto a
physical reference plane, this module produces a rectified "top-down"
view of that plane.  The input image is never modified — a new array
is always returned.

The corrected image represents the selected planar surface viewed
perpendicular to it.  Content *off* the plane (objects at other
heights) is not geometrically corrected — that is a property of
planar homographies, not a limitation of this code.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import cv2
import numpy as np

from src.calibration.calibration_config import CalibrationConfig
from src.calibration.calibration_validator import (
    validate_homography_matrix,
    validate_output_dimensions,
)
from src.calibration.exceptions import PerspectiveCorrectionError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class PerspectiveCorrector:
    """
    Produces perspective-corrected (rectified) images from a
    homography.
    """

    def __init__(self, config: Optional[CalibrationConfig] = None) -> None:
        self._config = config if config is not None else CalibrationConfig()

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_image(image: object) -> np.ndarray:
        """Raise PerspectiveCorrectionError when *image* is unusable."""
        if image is None:
            raise PerspectiveCorrectionError("Image must not be None.")
        if not isinstance(image, np.ndarray):
            raise PerspectiveCorrectionError(
                f"Image must be a numpy.ndarray, got {type(image).__name__}."
            )
        if image.size == 0:
            raise PerspectiveCorrectionError("Image is empty (zero elements).")
        if image.ndim not in (2, 3):
            raise PerspectiveCorrectionError(
                f"Image must be 2-D (grayscale) or 3-D (color), "
                f"got {image.ndim}-D."
            )
        return image

    @staticmethod
    def _validate_homography(homography: object) -> np.ndarray:
        """Raise PerspectiveCorrectionError when *homography* is unusable."""
        validation = validate_homography_matrix(homography)
        if not validation.is_valid:
            raise PerspectiveCorrectionError(
                "Invalid homography: " + " ".join(validation.errors)
            )
        return np.asarray(homography, dtype=np.float64)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def correct(
        self,
        image: np.ndarray,
        homography: np.ndarray,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Warp *image* onto the calibrated plane described by
        *homography*.

        Parameters
        ----------
        image : np.ndarray
            Source image (BGR or grayscale).  Never modified.
        homography : np.ndarray
            Valid 3x3 homography.  The semantics of the mapping (image
            to plane, or plane to image) depend on how the matrix was
            computed; for plane-to-image matrices (computed from image
            -> plane correspondences, then inverted), a top-down view
            is obtained.
        output_size : tuple (width, height), optional
            Size of the corrected output in pixels.  Defaults to the
            configured plane dimensions.

        Returns
        -------
        np.ndarray
            A new perspective-corrected image of size
            ``(height, width)``.

        Raises
        ------
        PerspectiveCorrectionError
            On invalid images, matrices, or output sizes.
        """
        self._validate_image(image)
        matrix = self._validate_homography(homography)

        if output_size is None:
            width = self._config.plane_width
            height = self._config.plane_height
        else:
            if (
                not isinstance(output_size, (tuple, list))
                or len(output_size) != 2
            ):
                raise PerspectiveCorrectionError(
                    f"output_size must be a (width, height) tuple, got "
                    f"{output_size!r}."
                )
            width, height = int(output_size[0]), int(output_size[1])
            dim_validation = validate_output_dimensions(width, height)
            if not dim_validation.is_valid:
                raise PerspectiveCorrectionError(
                    "Invalid output dimensions: "
                    + " ".join(dim_validation.errors)
                )

        try:
            corrected = cv2.warpPerspective(
                image, matrix, (width, height)
            )
        except cv2.error as exc:  # pragma: no cover - defensive
            raise PerspectiveCorrectionError(
                f"cv2.warpPerspective raised an internal error: {exc}"
            ) from exc

        logger.debug(
            "Perspective correction produced a %dx%d plane image.",
            width, height,
        )
        return corrected
