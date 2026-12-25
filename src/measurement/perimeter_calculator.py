"""
measurement.perimeter_calculator
---------------------------------
Real-world perimeter calculation (Phase 7).

PerimeterCalculator computes the physical perimeter of a detected
object using one of two calibration strategies:

Case A — Simple scale calibration
    The pixel-based arc length is divided by ``pixels_per_unit``:

        real_perimeter = pixel_perimeter / pixels_per_unit

    The pixel perimeter (``obj.perimeter``) is already computed by
    ``cv2.arcLength(contour, True)`` in Phase 5, so it is reused
    directly.

Case B — Perspective-corrected planar measurement
    The contour points are projected into calibrated-plane
    coordinates using the Phase 6 ``CoordinateTransformer``.  The
    Euclidean distances between consecutive projected points are
    summed, including the closing segment from the last point back
    to the first:

        perimeter = Σ ‖p[i+1] – p[i]‖  (closed polygon)

Assumptions
-----------
- The object lies on the calibrated plane.
- An uncorrected pixel perimeter must never be treated as a
  physical perimeter: the two paths are strictly separated.
- Closing the polygon (including the last → first segment) is
  required for a correct perimeter; this is consistent with
  ``cv2.arcLength(..., True)``.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

from src.calibration.calibration_profile import CalibrationProfile
from src.detection.detection_result import DetectedObject
from src.measurement.coordinate_measurement import CoordinateMeasurer
from src.measurement.exceptions import PerimeterCalculationError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


def _closed_polygon_perimeter(points: np.ndarray) -> float:
    """
    Compute the perimeter of a closed polygon from its vertex array.

    Parameters
    ----------
    points : np.ndarray, shape (N, 2)
        Polygon vertices in order.  The last segment connects
        ``points[-1]`` back to ``points[0]``.

    Returns
    -------
    float
        Sum of all segment lengths.
    """
    n = points.shape[0]
    if n == 0:
        return 0.0
    total = 0.0
    for i in range(n):
        segment = points[(i + 1) % n] - points[i]
        total += float(np.linalg.norm(segment))
    return total


class PerimeterCalculator:
    """
    Computes real-world perimeter for a single object.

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
        Calculate the object's physical perimeter.

        Parameters
        ----------
        obj : DetectedObject

        Returns
        -------
        float or None
            Physical perimeter in the calibration profile's unit.
            ``None`` on failure.

        Raises
        ------
        PerimeterCalculationError
            Only for structural problems (empty contour).
        """
        contour = np.asarray(obj.contour, dtype=np.float64)
        if contour.size == 0:
            raise PerimeterCalculationError(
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
        Scale-based perimeter (Case A).

        Uses the pixel perimeter already computed by Phase 5.
        """
        ppu = self._profile.pixels_per_unit
        if ppu is None or ppu <= 0 or not math.isfinite(ppu):
            logger.error(
                "Scale profile %s has invalid pixels_per_unit %r.",
                self._profile.profile_id, ppu,
            )
            return None

        pixel_perimeter = obj.perimeter
        if not math.isfinite(pixel_perimeter) or pixel_perimeter < 0:
            logger.error(
                "Object %d has invalid pixel perimeter %r.",
                obj.object_id, pixel_perimeter,
            )
            return None

        perimeter = pixel_perimeter / ppu
        if not math.isfinite(perimeter):
            logger.error(
                "Non-finite scale perimeter for object %d.",
                obj.object_id,
            )
            return None

        return perimeter

    # ------------------------------------------------------------------
    # Case B: perspective planar
    # ------------------------------------------------------------------

    def _calculate_perspective(self, obj: DetectedObject) -> Optional[float]:
        """
        Perspective-corrected perimeter (Case B).

        Projects contour points into plane coordinates, then sums
        the closed-polygon segment lengths.
        """
        contour = np.asarray(obj.contour, dtype=np.float64).reshape(-1, 2)
        n = contour.shape[0]

        if n == 0:
            raise PerimeterCalculationError(
                f"Object {obj.object_id}: contour has zero points after "
                f"reshape."
            )
        if n == 1:
            # A single point has zero perimeter.
            return 0.0
        if n == 2:
            # A line segment: perimeter = 2 × length (there and back).
            plane_pts = self._coord.contour_to_plane(contour)
            if plane_pts is None:
                return None
            length = float(np.linalg.norm(plane_pts[1] - plane_pts[0]))
            return 2.0 * length

        plane_pts = self._coord.contour_to_plane(contour)
        if plane_pts is None:
            logger.error(
                "Contour plane projection failed for object %d.",
                obj.object_id,
            )
            return None

        perimeter = _closed_polygon_perimeter(plane_pts)

        if not math.isfinite(perimeter):
            logger.error(
                "Non-finite planar perimeter for object %d.",
                obj.object_id,
            )
            return None
        if perimeter < 0:
            logger.error(
                "Negative planar perimeter (%r) for object %d.",
                perimeter, obj.object_id,
            )
            return None

        return perimeter
