"""
measurement.dimension_calculator
--------------------------------
Real-world width and height calculation (Phase 7).

DimensionCalculator computes the physical extent of a detected
object using one of two calibration strategies, selected by the
active ``CalibrationProfile``:

Case A — Simple scale calibration
    The object is assumed to lie flat on a plane viewed
    approximately normally by the camera, so a single
    pixels-per-unit factor applies across the object:

        real_length = pixel_length / pixels_per_unit

    The width and height are derived from the *rotated* minimum-area
    rectangle of the contour (``cv2.minAreaRect``) when the contour
    has enough points, falling back to the axis-aligned bounding box
    otherwise.  This avoids the classic error of treating the
    axis-aligned bbox extents of a rotated object as its physical
    width and height.

Case B — Perspective-corrected planar measurement
    The object's contour (or bbox corners) is first transformed
    into calibrated-plane coordinates using the Phase 6
    ``CoordinateTransformer``.  The minimum-area rectangle is then
    computed *in the plane coordinate system*, and its side lengths
    (Euclidean distances between adjacent rectangle corners) are the
    object's physical width and height.

Assumptions
-----------
- The object lies on the calibrated plane; objects elevated above it
  will be over- or under-estimated.
- The minimum-area rectangle is an approximation of the object's
  oriented extent; for strongly concave shapes it may not
  correspond to an intuitive "width" and "height".
- Width is reported as the longer rectangle side and height as the
  shorter side, so the pair is rotation-invariant.
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import cv2
import numpy as np

from src.calibration.calibration_profile import CalibrationProfile
from src.detection.detection_result import BoundingBox, DetectedObject
from src.measurement.coordinate_measurement import CoordinateMeasurer
from src.measurement.exceptions import DimensionCalculationError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Minimum contour points for a meaningful minimum-area rectangle.
_MIN_RECT_POINTS: int = 3


def _min_area_rect_sides(
    points: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute the (longer, shorter) side lengths of the minimum-area
    rectangle enclosing a 2-D point set.

    Parameters
    ----------
    points : np.ndarray, shape (N, 2)
        Points in any orthonormal coordinate system.

    Returns
    -------
    (long_side, short_side) : tuple[float, float]

    Raises
    ------
    DimensionCalculationError
        When the point set is degenerate or the rectangle sides are
        not finite / positive.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] < _MIN_RECT_POINTS:
        raise DimensionCalculationError(
            f"At least {_MIN_RECT_POINTS} points are required for a "
            f"minimum-area rectangle, got {pts.shape[0]}."
        )

    rect = cv2.minAreaRect(pts.astype(np.float32))
    (side_a, side_b) = rect[1]

    if not (math.isfinite(side_a) and math.isfinite(side_b)):
        raise DimensionCalculationError(
            f"Non-finite minimum-area rectangle sides: {(side_a, side_b)!r}."
        )
    if side_a <= 0 or side_b <= 0:
        raise DimensionCalculationError(
            f"Degenerate minimum-area rectangle sides: "
            f"({side_a}, {side_b})."
        )

    long_side = max(side_a, side_b)
    short_side = min(side_a, side_b)
    return float(long_side), float(short_side)


class DimensionCalculator:
    """
    Computes real-world width and height for a single object.

    Parameters
    ----------
    profile : CalibrationProfile
        The active, validated calibration profile.
    coordinate_measurer : CoordinateMeasurer
        Shared measurer providing plane projection of contours and
        bbox corners.
    """

    def __init__(
        self,
        profile: CalibrationProfile,
        coordinate_measurer: CoordinateMeasurer,
    ) -> None:
        self._profile = profile
        self._coord = coordinate_measurer

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calculate(
        self, obj: DetectedObject
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Calculate the object's physical width and height.

        Parameters
        ----------
        obj : DetectedObject

        Returns
        -------
        (width, height) : tuple[float | None, float | None]
            Physical dimensions in the calibration profile's unit.
            Both are None on failure; a partial result is not
            possible for dimensions.

        Raises
        ------
        DimensionCalculationError
            Only for structural problems (invalid bbox); calculation
            failures are returned as (None, None) after logging.
        """
        bbox = obj.bbox
        if bbox.width <= 0 or bbox.height <= 0:
            raise DimensionCalculationError(
                f"Object {obj.object_id} has an invalid bounding box: "
                f"{bbox!r}."
            )

        if self._profile.is_scale:
            return self._calculate_scale(obj)
        return self._calculate_perspective(obj)

    # ------------------------------------------------------------------
    # Case A: simple scale
    # ------------------------------------------------------------------

    def _calculate_scale(
        self, obj: DetectedObject
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Scale-based width / height (Case A).

        Uses the minimum-area rectangle of the contour in pixel
        space, converted through ``pixels_per_unit``.  Falls back to
        the axis-aligned bounding box when the contour is too small.
        """
        ppu = self._profile.pixels_per_unit
        if ppu is None or ppu <= 0 or not math.isfinite(ppu):
            logger.error(
                "Scale profile %s has invalid pixels_per_unit %r.",
                self._profile.profile_id, ppu,
            )
            return None, None

        contour = np.asarray(obj.contour, dtype=np.float64).reshape(-1, 2)

        if contour.shape[0] >= _MIN_RECT_POINTS:
            try:
                long_px, short_px = _min_area_rect_sides(contour)
            except DimensionCalculationError as exc:
                logger.warning(
                    "Minimum-area rectangle failed for object %d, "
                    "falling back to bbox: %s",
                    obj.object_id, exc,
                )
                long_px, short_px = float(obj.bbox_width), float(
                    obj.bbox_height
                )
        else:
            long_px, short_px = float(obj.bbox_width), float(obj.bbox_height)

        width = long_px / ppu
        height = short_px / ppu

        if not (math.isfinite(width) and math.isfinite(height)):
            logger.error(
                "Non-finite scale dimensions for object %d.",
                obj.object_id,
            )
            return None, None

        return width, height

    # ------------------------------------------------------------------
    # Case B: perspective planar
    # ------------------------------------------------------------------

    def _calculate_perspective(
        self, obj: DetectedObject
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Perspective-corrected width / height (Case B).

        The contour is projected into plane coordinates; the
        minimum-area rectangle is computed in the plane so that a
        rotated object yields its true oriented extent rather than
        the foreshortened image-space extents.
        """
        contour = np.asarray(obj.contour, dtype=np.float64).reshape(-1, 2)

        if contour.shape[0] >= _MIN_RECT_POINTS:
            plane_pts = self._coord.contour_to_plane(contour)
            if plane_pts is None:
                logger.error(
                    "Contour plane projection failed for object %d.",
                    obj.object_id,
                )
                return None, None
            try:
                width, height = _min_area_rect_sides(plane_pts)
                return width, height
            except DimensionCalculationError as exc:
                logger.warning(
                    "Plane min-area rectangle failed for object %d: %s",
                    obj.object_id, exc,
                )
                # Fall through to the bbox-corner approach.

        # Fallback: project the four bbox corners and use the
        # opposing-edge distances in the plane.
        corners = self._coord.bbox_corners_to_plane(obj.bbox)
        if corners is None:
            logger.error(
                "Bbox-corner plane projection failed for object %d.",
                obj.object_id,
            )
            return None, None

        width = float(
            np.linalg.norm(corners[1] - corners[0])
            + np.linalg.norm(corners[2] - corners[3])
        ) / 2.0
        height = float(
            np.linalg.norm(corners[3] - corners[0])
            + np.linalg.norm(corners[2] - corners[1])
        ) / 2.0

        if not (
            math.isfinite(width) and math.isfinite(height)
            and width > 0 and height > 0
        ):
            logger.error(
                "Non-finite or non-positive planar dimensions for "
                "object %d: (%r, %r).",
                obj.object_id, width, height,
            )
            return None, None

        return width, height
