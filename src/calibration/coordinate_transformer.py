"""
calibration.coordinate_transformer
---------------------------------
Coordinate transformation between the image plane (pixels) and the
calibrated physical plane (real-world units) using
``cv2.perspectiveTransform`` (Phase 6).

Coordinate systems
------------------
- **Image coordinates**: ``(x, y)`` in pixels, origin at the
  top-left corner, x to the right, y down.
- **Plane coordinates**: ``(x, y)`` in the calibration unit (e.g.
  cm), origin at the origin chosen when the real-world reference
  points were defined.

The forward homography (image -> plane) is stored; its inverse
(plane -> image) is computed once and cached.  All transforms accept
either a single ``(x, y)`` point or an ``(N, 2)`` array / list of
points.

This module deliberately performs **no measurement logic** — no
widths, heights, or areas.  Those belong to Phase 7.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.calibration.calibration_validator import (
    as_point_array,
    validate_homography_matrix,
)
from src.calibration.exceptions import (
    CoordinateTransformError,
    HomographyError,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

PointLike = Union[Sequence[float], np.ndarray]


class CoordinateTransformer:
    """
    Transforms points between image and calibration-plane coordinate
    systems under a stored homography.
    """

    def __init__(self, homography: np.ndarray) -> None:
        """
        Parameters
        ----------
        homography : np.ndarray
            Valid 3x3 matrix mapping image (pixel) points to plane
            (real-world unit) points.  The inverse is computed and
            cached for plane-to-image mapping.
        """
        validation = validate_homography_matrix(homography)
        if not validation.is_valid:
            raise CoordinateTransformError(
                "Cannot initialise transformer with an invalid homography: "
                + " ".join(validation.errors)
            )
        self._homography = np.asarray(homography, dtype=np.float64)
        try:
            self._inverse = np.linalg.inv(self._homography)
        except np.linalg.LinAlgError as exc:
            raise CoordinateTransformError(
                f"Homography is not invertible: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def homography(self) -> np.ndarray:
        """The image-to-plane homography (3x3, float64)."""
        return self._homography

    @property
    def inverse(self) -> np.ndarray:
        """The plane-to-image homography (3x3, float64)."""
        return self._inverse

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _prepare(points: PointLike, name: str) -> np.ndarray:
        """Validate and shape points into (N, 1, 2) float64."""
        try:
            arr = as_point_array(points, name)
        except Exception as exc:
            raise CoordinateTransformError(str(exc)) from exc
        return arr.reshape(-1, 1, 2)

    @staticmethod
    def _apply(
        points: np.ndarray, matrix: np.ndarray
    ) -> np.ndarray:
        """Apply a homography via cv2.perspectiveTransform."""
        return cv2.perspectiveTransform(
            points.astype(np.float64), matrix.astype(np.float64)
        ).reshape(-1, 2)

    # ------------------------------------------------------------------
    # Public API — image → plane
    # ------------------------------------------------------------------

    def to_plane(self, points: PointLike) -> np.ndarray:
        """
        Transform image (pixel) points into calibration-plane
        coordinates.

        Parameters
        ----------
        points : single (x, y) pair or (N, 2) array-like
            Image coordinates in pixels.

        Returns
        -------
        np.ndarray, shape (N, 2)
            Plane coordinates in the calibration unit.

        Raises
        ------
        CoordinateTransformError
            On malformed points or transform failure.
        """
        prepared = self._prepare(points, "points")
        return self._apply(prepared, self._homography)

    def single_to_plane(self, x: float, y: float) -> Tuple[float, float]:
        """Convenience wrapper returning one transformed point as a tuple."""
        result = self.to_plane([x, y])
        return float(result[0, 0]), float(result[0, 1])

    # ------------------------------------------------------------------
    # Public API — plane → image
    # ------------------------------------------------------------------

    def to_image(self, points: PointLike) -> np.ndarray:
        """
        Transform calibration-plane points back into image (pixel)
        coordinates using the cached inverse homography.

        Parameters
        ----------
        points : single (x, y) pair or (N, 2) array-like
            Plane coordinates in the calibration unit.

        Returns
        -------
        np.ndarray, shape (N, 2)
            Image coordinates in pixels.
        """
        prepared = self._prepare(points, "points")
        return self._apply(prepared, self._inverse)

    def single_to_image(self, x: float, y: float) -> Tuple[float, float]:
        """Convenience wrapper returning one inverse-transformed point."""
        result = self.to_image([x, y])
        return float(result[0, 0]), float(result[0, 1])

    # ------------------------------------------------------------------

    def round_trip(self, points: PointLike) -> np.ndarray:
        """
        Apply the forward then the inverse transform — used to verify
        numerical consistency of the transformation pair.
        """
        return self.to_image(self.to_plane(points))
