"""
detection.bounding_box
----------------------
Bounding-rectangle calculation for contours.

BoundingBoxCalculator converts an OpenCV contour into the
``BoundingBox`` dataclass defined in ``detection_result.py``,
adding centre coordinates and pixel area as derived properties.

The calculator wraps ``cv2.boundingRect``, which returns the
axis-aligned rectangle::

    x, y, w, h = cv2.boundingRect(contour)

The rectangle tightly encloses every contour point: its top-left
corner ``(x, y)`` is the minimum column/row of the contour and
``(x + w, y + h)`` is the exclusive bottom-right limit.

Usage
-----
    from src.detection.bounding_box import BoundingBoxCalculator

    calc  = BoundingBoxCalculator()
    bbox  = calc.from_contour(contour)
    print(bbox.x, bbox.y, bbox.width, bbox.height)
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from src.detection.detection_result import BoundingBox
from src.detection.exceptions import BoundingBoxError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _validate_contour(contour: Optional[np.ndarray]) -> None:
    """
    Raise BoundingBoxError when *contour* is unusable.

    A usable contour is a numpy array with at least one (x, y) point.
    """
    if contour is None:
        raise BoundingBoxError("Contour must not be None.")
    if not isinstance(contour, np.ndarray):
        raise BoundingBoxError(
            f"Contour must be a numpy.ndarray, got {type(contour).__name__}."
        )
    if contour.size == 0:
        raise BoundingBoxError("Contour is empty (zero points).")
    if contour.ndim < 2:
        raise BoundingBoxError(
            f"Contour must be at least 2-D, got {contour.ndim}-D "
            f"with shape {contour.shape}."
        )


# ---------------------------------------------------------------------------
# BoundingBoxCalculator
# ---------------------------------------------------------------------------

class BoundingBoxCalculator:
    """
    Calculate bounding rectangles for contours.

    The class is stateless; a single instance can be shared across
    threads and frames.
    """

    def __init__(self) -> None:
        logger.debug("BoundingBoxCalculator initialised.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def from_contour(self, contour: np.ndarray) -> BoundingBox:
        """
        Compute the axis-aligned bounding rectangle of *contour*.

        Parameters
        ----------
        contour:
            Contour array as returned by ``cv2.findContours``
            (``(N, 1, 2)``) or an ``(N, 2)`` point set.

        Returns
        -------
        BoundingBox
            Bounding rectangle with x, y, width, height, and derived
            centre/area properties.

        Raises
        ------
        BoundingBoxError
            If the contour is malformed or OpenCV fails.
        """
        _validate_contour(contour)

        try:
            x, y, w, h = cv2.boundingRect(contour)
        except cv2.error as exc:
            raise BoundingBoxError(
                f"cv2.boundingRect failed for contour with shape "
                f"{contour.shape}: {exc}"
            ) from exc

        if w <= 0 or h <= 0:
            raise BoundingBoxError(
                f"cv2.boundingRect produced a degenerate rectangle "
                f"(x={x}, y={y}, w={w}, h={h})."
            )

        return BoundingBox(x=int(x), y=int(y), width=int(w), height=int(h))

    def from_contours(
        self, contours: list
    ) -> list:
        """
        Compute bounding rectangles for a list of contours.

        Parameters
        ----------
        contours:
            Iterable of contour arrays.  ``None`` entries and empty
            lists are handled by returning an empty / skipped result
            set: malformed contours raise the same
            ``BoundingBoxError`` as ``from_contour``.

        Returns
        -------
        list[BoundingBox]
            One BoundingBox per input contour, in the same order.
        """
        if contours is None:
            return []
        return [self.from_contour(c) for c in contours]

    def from_point(
        self, x: int, y: int, width: int, height: int
    ) -> BoundingBox:
        """
        Construct a BoundingBox directly from rectangle coordinates.

        Provided for callers (e.g. tests, future trackers) that have
        rectangle data rather than a contour.

        Raises
        ------
        BoundingBoxError
            If width or height is non-positive.
        """
        if width <= 0 or height <= 0:
            raise BoundingBoxError(
                f"Bounding box dimensions must be positive, "
                f"got w={width}, h={height}."
            )
        return BoundingBox(
            x=int(x), y=int(y), width=int(width), height=int(height)
        )

    def __repr__(self) -> str:
        return "BoundingBoxCalculator()"
