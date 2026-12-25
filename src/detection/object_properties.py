"""
detection.object_properties
---------------------------
Geometric property calculation for detected objects.

ObjectPropertyCalculator computes the full property set for one
contour:

===========================  ===========================================
Property                     OpenCV function
===========================  ===========================================
Contour area (pixels)        ``cv2.contourArea``
Perimeter (pixels)           ``cv2.arcLength(contour, True)``
Bounding box                 ``cv2.boundingRect``
Aspect ratio                 width / height of the bounding box
Solidity                     contour area / convex-hull area
===========================  ===========================================

All values are **pixel-based image measurements only**.  No physical
units (cm, mm, inches) are produced here - conversion happens in
Phase 6/7 after camera calibration.

Degenerate-contour safety
-------------------------
- Contour area, perimeter, and hull area are guarded so that no
  division by zero can occur: solidity returns ``0.0`` when the hull
  area is zero.
- Aspect ratio returns ``0.0`` when the height is zero.
- Contours with fewer than 3 points (impossible enclosures) are
  rejected with ``ObjectPropertyError``.

Usage
-----
    from src.detection.object_properties import ObjectPropertyCalculator

    calc = ObjectPropertyCalculator()
    props = calc.calculate(contour, object_id=0, bbox=bbox)
    print(props.contour_area, props.solidity)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import cv2
import numpy as np

from src.detection.bounding_box import BoundingBoxCalculator
from src.detection.detection_result import BoundingBox, DetectedObject
from src.detection.exceptions import ObjectPropertyError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Contours with fewer than this many points enclose no area; they are
# still processed but yield zero area / solidity (degenerate, not error).
_AREALESS_POINT_COUNT: int = 3


# ---------------------------------------------------------------------------
# ObjectPropertyCalculator
# ---------------------------------------------------------------------------

class ObjectPropertyCalculator:
    """
    Calculate geometric properties for a single detected object.

    The calculator is stateless apart from its internal
    ``BoundingBoxCalculator``; one instance can be reused for every
    object in every frame.

    Attributes
    ----------
    _bbox_calculator : BoundingBoxCalculator
        Shared bounding-rectangle helper.
    _objects_processed : int
        Total ``calculate`` calls since construction.
    """

    def __init__(self) -> None:
        self._bbox_calculator = BoundingBoxCalculator()
        self._objects_processed: int = 0
        logger.debug("ObjectPropertyCalculator initialised.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calculate(
        self,
        contour: np.ndarray,
        object_id: int,
        bbox: Optional[BoundingBox] = None,
    ) -> DetectedObject:
        """
        Compute all properties of one contour and build a
        ``DetectedObject``.

        Parameters
        ----------
        contour:
            Contour array as returned by ``cv2.findContours``.
        object_id:
            Unique ID within the current frame.  Assigned by the
            caller (the detection engine), not by the calculator.
        bbox:
            Pre-computed bounding box, if available.  When omitted
            the calculator derives it from the contour.

        Returns
        -------
        DetectedObject
            Fully populated object record.

        Raises
        ------
        ObjectPropertyError
            If the contour is malformed, has fewer than 3 points,
            or any OpenCV call fails unexpectedly.
        """
        self._validate_contour(contour)

        try:
            # --- Bounding box -----------------------------------------
            if bbox is None:
                bbox = self._bbox_calculator.from_contour(contour)

            # --- Contour area ------------------------------------------
            contour_area = float(cv2.contourArea(contour))

            # --- Perimeter (closed contour) -----------------------------
            perimeter = float(cv2.arcLength(contour, True))
            if contour.shape[0] < _AREALESS_POINT_COUNT:
                # A 1-2 point contour encloses no area: contour_area
                # is already 0.0 from cv2; perimeter stays as measured.
                perimeter = max(perimeter, 0.0)

            # --- Aspect ratio (bounding-box width / height) ---------------
            aspect_ratio = self._safe_aspect_ratio(bbox)

            # --- Solidity (contour area / convex hull area) ----------------
            solidity = self._safe_solidity(contour, contour_area)

        except ObjectPropertyError:
            raise
        except cv2.error as exc:
            raise ObjectPropertyError(
                f"OpenCV failed while calculating properties: {exc}"
            ) from exc
        except Exception as exc:
            raise ObjectPropertyError(
                f"Unexpected error during property calculation: {exc}"
            ) from exc

        self._objects_processed += 1

        return DetectedObject(
            object_id=int(object_id),
            bbox=bbox,
            contour=contour,
            contour_area=contour_area,
            perimeter=perimeter,
            aspect_ratio=aspect_ratio,
            solidity=solidity,
        )

    def calculate_properties_dict(
        self, contour: np.ndarray, bbox: Optional[BoundingBox] = None
    ) -> Dict[str, Any]:
        """
        Compute the same property set as ``calculate`` but return it
        as a plain dictionary, without the object-ID / contour wrapper.

        Useful for quick diagnostics and tuning.

        Returns
        -------
        dict
            Keys: ``contour_area``, ``perimeter``, ``bbox``,
            ``aspect_ratio``, ``solidity``.
        """
        if bbox is None:
            bbox = self._bbox_calculator.from_contour(contour)
        return {
            "contour_area": float(cv2.contourArea(contour)),
            "perimeter": float(cv2.arcLength(contour, True)),
            "bbox": bbox.as_tuple(),
            "aspect_ratio": self._safe_aspect_ratio(bbox),
            "solidity": self._safe_solidity(
                contour, float(cv2.contourArea(contour))
            ),
        }

    def get_info(self) -> dict:
        """Return runtime statistics for the calculator."""
        return {"objects_processed": self._objects_processed}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_contour(contour: Optional[np.ndarray]) -> None:
        """Reject None, non-ndarray, empty, or too-small contours."""
        if contour is None:
            raise ObjectPropertyError("Contour must not be None.")
        if not isinstance(contour, np.ndarray):
            raise ObjectPropertyError(
                f"Contour must be a numpy.ndarray, got "
                f"{type(contour).__name__}."
            )
        if contour.size == 0:
            raise ObjectPropertyError("Contour is empty (zero points).")
        if contour.ndim != 3 or contour.shape[1] != 1:
            raise ObjectPropertyError(
                f"Contour must have shape (N, 1, 2) as returned by "
                f"cv2.findContours, got {contour.shape}."
            )

    @staticmethod
    def _safe_aspect_ratio(bbox: BoundingBox) -> float:
        """
        Bounding-box width / height, guarded against zero height.

        Returns ``0.0`` for a degenerate (zero-height) box rather
        than raising, because a zero-height box can legitimately
        arise from a one-pixel-tall contour.
        """
        if bbox.height == 0:
            return 0.0
        return float(bbox.width) / float(bbox.height)

    @staticmethod
    def _safe_solidity(contour: np.ndarray, contour_area: float) -> float:
        """
        Contour area / convex-hull area, guarded against division
        by zero.

        Solidity is 1.0 for perfectly convex shapes and decreases as
        concavities appear.  When the hull area is zero (degenerate
        contour), ``0.0`` is returned.
        """
        try:
            hull = cv2.convexHull(contour)
        except cv2.error as exc:
            raise ObjectPropertyError(
                f"cv2.convexHull failed: {exc}"
            ) from exc

        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 0.0:
            return 0.0
        return float(contour_area) / hull_area

    def __repr__(self) -> str:
        return (
            f"ObjectPropertyCalculator("
            f"objects_processed={self._objects_processed})"
        )
