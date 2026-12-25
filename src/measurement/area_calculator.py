"""
measurement.area_calculator
---------------------------
Real-world area calculation (Phase 7).

AreaCalculator computes the physical area of a detected object using
one of two calibration strategies:

Case A — Simple scale calibration
    The pixel-based contour area (from ``cv2.contourArea``) is
    divided by ``pixels_per_unit²`` to yield physical area:

        real_area = pixel_area / (pixels_per_unit ** 2)

Case B — Perspective-corrected planar measurement
    The contour is first projected into calibrated-plane
    coordinates using the Phase 6 ``CoordinateTransformer``, then
    the polygon area is computed in the plane via
    ``cv2.contourArea``.  This corrects for perspective distortion.

Assumptions
-----------
- The object lies on the calibrated plane; elevated objects will be
  over- or under-estimated.
- The contour is a good representation of the object boundary;
  incomplete segmentation produces incomplete area.
- For scale calibration, the pixels-per-unit factor is assumed
  constant over the object region.

Notes
-----
An object with fewer than 3 contour points has zero polygon area by
definition, which is a valid geometric result.  The calculator does
not raise an error but returns 0.0, which the validator later flags
as physically implausible (or the caller may treat it as a degenerate
case).
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import cv2
import numpy as np

from src.calibration.calibration_profile import CalibrationProfile
from src.detection.detection_result import DetectedObject
from src.measurement.coordinate_measurement import CoordinateMeasurer
from src.measurement.exceptions import AreaCalculationError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class AreaCalculator:
    """
    Computes real-world area for a single object.

    Parameters
    ----------
    profile : CalibrationProfile
        The active, validated calibration profile.
    coordinate_measurer : CoordinateMeasurer
        Shared measurer providing plane projection of contours.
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

    def calculate(self, obj: DetectedObject) -> Optional[float]:
        """
        Calculate the object's physical area.

        Parameters
        ----------
        obj : DetectedObject

        Returns
        -------
        float or None
            Physical area in the calibration profile's squared unit.
            ``None`` on failure.

        Raises
        ------
        AreaCalculationError
            Only for structural problems (invalid contour array);
            calculation failures are returned as None after logging.
        """
        contour = np.asarray(obj.contour, dtype=np.float64)
        if contour.size == 0:
            raise AreaCalculationError(
                f"Object {obj.object_id} has an empty contour."
            )

        if self._profile.is_scale:
            return self._calculate_scale(obj)
        return self._calculate_perspective(obj)

    # ------------------------------------------------------------------
    # Case A: simple scale
    # ------------------------------------------------------------------

    def _calculate_scale(self, obj: DetectedObject) -> Optional[float]:
        """
        Scale-based area (Case A).

        The pixel-area measurement from Phase 5 (``obj.contour_area``)
        is already a cv2.contourArea result, so we reuse it rather
        than calling contourArea again.
        """
        ppu = self._profile.pixels_per_unit
        if ppu is None or ppu <= 0 or not math.isfinite(ppu):
            logger.error(
                "Scale profile %s has invalid pixels_per_unit %r.",
                self._profile.profile_id, ppu,
            )
            return None

        pixel_area = obj.contour_area
        if not math.isfinite(pixel_area) or pixel_area < 0:
            logger.error(
                "Object %d has invalid pixel-area %r.",
                obj.object_id, pixel_area,
            )
            return None

        # Scale conversion: divide by ppu².
        area = pixel_area / (ppu ** 2)
        if not math.isfinite(area):
            logger.error(
                "Non-finite scale area for object %d.",
                obj.object_id,
            )
            return None

        return area

    # ------------------------------------------------------------------
    # Case B: perspective planar
    # ------------------------------------------------------------------

    def _calculate_perspective(self, obj: DetectedObject) -> Optional[float]:
        """
        Perspective-corrected area (Case B).

        The contour is projected into plane coordinates and the
        polygon area is computed in the plane.
        """
        contour = np.asarray(obj.contour, dtype=np.float64).reshape(-1, 2)

        # Degenerate check: at least 3 points.
        if contour.shape[0] < 3:
            # This is a valid geometric result — a line or point has
            # zero area — but log it at debug level for awareness.
            logger.debug(
                "Object %d has %d contour point(s); polygon area is 0.",
                obj.object_id, contour.shape[0],
            )
            return 0.0

        plane_pts = self._coord.contour_to_plane(contour)
        if plane_pts is None:
            logger.error(
                "Contour plane projection failed for object %d.",
                obj.object_id,
            )
            return None

        # Reshape to (N, 1, 2) as required by cv2.contourArea.
        plane_contour = plane_pts.reshape(-1, 1, 2).astype(np.float32)
        area = cv2.contourArea(plane_contour)

        if not math.isfinite(area):
            logger.error(
                "Non-finite planar area for object %d.",
                obj.object_id,
            )
            return None
        if area < 0:
            logger.error(
                "Negative planar area (%r) for object %d.",
                area, obj.object_id,
            )
            return None

        return float(area)
