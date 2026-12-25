"""
measurement.coordinate_measurement
-----------------------------------
Object-position measurement on the calibrated plane (Phase 7).

CoordinateMeasurer translates an object's pixel-space position into
calibrated-plane coordinates.  It is the only module that calls
``CoordinateTransformer`` for position queries; dimension, area, and
perimeter calculators call it too when they need contour points
projected onto the calibrated plane.

The module clearly distinguishes:
- **Pixel coordinates**: integers / floats in the original image
  frame (x right, y down, origin at the top-left corner).
- **Plane coordinates**: floats in the physical unit of the active
  calibration profile, defined by the real-world reference-point
  arrangement used at calibration time.

This module performs no scale conversion — that is done by
DimensionCalculator and friends.
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import numpy as np

from src.calibration.calibration_profile import (
    CalibrationMethod,
    CalibrationProfile,
)
from src.calibration.coordinate_transformer import CoordinateTransformer
from src.calibration.exceptions import CoordinateTransformError
from src.detection.detection_result import BoundingBox, DetectedObject
from src.measurement.exceptions import CoordinateMeasurementError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class CoordinateMeasurer:
    """
    Computes pixel-space and calibrated-plane positions of objects.

    Parameters
    ----------
    profile : CalibrationProfile
        Active calibration profile (SCALE or PERSPECTIVE).  Used to
        create a ``CoordinateTransformer`` for PERSPECTIVE profiles.
    """

    def __init__(self, profile: CalibrationProfile) -> None:
        self._profile = profile
        self._transformer: Optional[CoordinateTransformer] = None

        if profile.is_perspective and profile.homography is not None:
            try:
                self._transformer = CoordinateTransformer(profile.homography)
                logger.debug(
                    "CoordinateMeasurer built transformer for profile %s.",
                    profile.profile_id,
                )
            except CoordinateTransformError as exc:
                raise CoordinateMeasurementError(
                    f"Cannot build coordinate transformer for profile "
                    f"{profile.profile_id!r}: {exc}"
                ) from exc

    # ------------------------------------------------------------------
    # Pixel-space centre
    # ------------------------------------------------------------------

    @staticmethod
    def center_pixels(
        bbox: BoundingBox,
    ) -> Tuple[float, float]:
        """
        Return the bounding-box centre in pixel coordinates.

        Parameters
        ----------
        bbox : BoundingBox

        Returns
        -------
        (center_x_px, center_y_px) : tuple[float, float]
        """
        return float(bbox.center_x), float(bbox.center_y)

    # ------------------------------------------------------------------
    # Plane-space centre (perspective)
    # ------------------------------------------------------------------

    def center_plane(
        self, bbox: BoundingBox
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Return the bounding-box centre in calibrated-plane coordinates.

        For a SCALE profile the plane origin coincides with the image
        origin, so this method returns the pixel centre directly (but
        normalised by pixels_per_unit to give physical units).

        For a PERSPECTIVE profile the centre is transformed through the
        homography.

        Returns
        -------
        (cx_plane, cy_plane) : tuple[float | None, float | None]
            None values indicate that the transform failed.
        """
        cx_px, cy_px = self.center_pixels(bbox)

        if self._profile.is_scale:
            ppu = self._profile.pixels_per_unit
            if ppu and ppu > 0:
                return cx_px / ppu, cy_px / ppu
            return None, None

        # Perspective path.
        if self._transformer is None:
            return None, None

        try:
            cx_plane, cy_plane = self._transformer.single_to_plane(
                cx_px, cy_px
            )
            if not (math.isfinite(cx_plane) and math.isfinite(cy_plane)):
                logger.warning(
                    "Non-finite plane centre for bbox %s.", bbox
                )
                return None, None
            return cx_plane, cy_plane
        except CoordinateTransformError as exc:
            logger.warning(
                "Plane-centre transform failed for bbox %s: %s", bbox, exc
            )
            return None, None

    # ------------------------------------------------------------------
    # Contour-point projection
    # ------------------------------------------------------------------

    def contour_to_plane(
        self, contour: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Project all points of a contour into calibrated-plane
        coordinates.

        Parameters
        ----------
        contour : np.ndarray
            Shape ``(N, 1, 2)`` or ``(N, 2)`` as returned by
            ``cv2.findContours``.

        Returns
        -------
        np.ndarray, shape (N, 2)
            Contour points in calibrated-plane coordinates, or
            ``None`` if the transform failed.

        Notes
        -----
        This method is used by ``AreaCalculator`` and
        ``PerimeterCalculator`` for perspective measurement.  It must
        not be called for SCALE profiles.
        """
        if self._transformer is None:
            raise CoordinateMeasurementError(
                "contour_to_plane requires a perspective calibration "
                "profile with a valid homography."
            )

        points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
        if points.shape[0] == 0:
            return None

        try:
            plane_pts = self._transformer.to_plane(points)
        except CoordinateTransformError as exc:
            logger.warning(
                "Contour plane projection failed: %s", exc
            )
            return None

        if not np.all(np.isfinite(plane_pts)):
            logger.warning("Non-finite values after contour projection.")
            return None

        return plane_pts

    # ------------------------------------------------------------------
    # Bounding-box corner projection (perspective)
    # ------------------------------------------------------------------

    def bbox_corners_to_plane(
        self, bbox: BoundingBox
    ) -> Optional[np.ndarray]:
        """
        Project the four axis-aligned bounding-box corners into
        calibrated-plane coordinates.

        Returns
        -------
        np.ndarray, shape (4, 2) or None
            Corners in order: TL, TR, BR, BL.
        """
        if self._transformer is None:
            return None

        corners = np.array(
            [
                [bbox.x, bbox.y],       # TL
                [bbox.x2, bbox.y],      # TR
                [bbox.x2, bbox.y2],     # BR
                [bbox.x, bbox.y2],      # BL
            ],
            dtype=np.float64,
        )
        try:
            plane_corners = self._transformer.to_plane(corners)
        except CoordinateTransformError as exc:
            logger.warning(
                "Bbox-corner plane projection failed: %s", exc
            )
            return None

        if not np.all(np.isfinite(plane_corners)):
            return None

        return plane_corners
