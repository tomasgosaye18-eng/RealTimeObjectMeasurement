"""
detection.detection_result
---------------------------
Data structures for contour-based object detection results.

These dataclasses form the contract between the Phase 5 detection
engine and all downstream consumers (visualization now, physical
measurement in Phase 7).  They intentionally contain **no**
visualization logic and no physical-unit conversions - every spatial
value is expressed in image pixels.

Structures
----------
BoundingBox
    Axis-aligned bounding rectangle of a detected object.
DetectedObject
    One accepted contour plus all of its calculated properties.
DetectionResult
    Full outcome of a single ``ContourDetector.detect`` call.

Usage
-----
    from src.detection import ContourDetector

    detector = ContourDetector()
    result = detector.detect(binary_mask)

    for obj in result.objects:
        print(obj.object_id, obj.bbox.width, obj.bbox.height)
    print(result.object_count)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# BoundingBox
# ---------------------------------------------------------------------------

@dataclass
class BoundingBox:
    """
    Axis-aligned bounding rectangle of a detected object.

    All coordinates follow OpenCV conventions: the origin is the
    top-left corner of the image, x increases rightwards, y increases
    downwards, and pixel indices refer to the top-left corner of each
    pixel.

    Attributes
    ----------
    x : int
        Left-edge x coordinate (inclusive).
    y : int
        Top-edge y coordinate (inclusive).
    width : int
        Width in pixels (>= 1).
    height : int
        Height in pixels (>= 1).
    """

    x: int
    y: int
    width: int
    height: int

    @property
    def center_x(self) -> float:
        """Horizontal centre coordinate in pixels."""
        return self.x + self.width / 2.0

    @property
    def center_y(self) -> float:
        """Vertical centre coordinate in pixels."""
        return self.y + self.height / 2.0

    @property
    def area(self) -> int:
        """Bounding-box area in pixels (width * height)."""
        return self.width * self.height

    @property
    def x2(self) -> int:
        """Right-edge x coordinate (exclusive)."""
        return self.x + self.width

    @property
    def y2(self) -> int:
        """Bottom-edge y coordinate (exclusive)."""
        return self.y + self.height

    def as_tuple(self) -> tuple:
        """Return ``(x, y, width, height)`` - the ``cv2.boundingRect`` layout."""
        return (self.x, self.y, self.width, self.height)

    def as_int_tuple(self) -> tuple:
        """Return ``((x, y), (x2, y2))`` - the ``cv2.rectangle`` layout."""
        return ((self.x, self.y), (self.x2, self.y2))

    def __repr__(self) -> str:
        return (
            f"BoundingBox(x={self.x}, y={self.y}, w={self.width}, "
            f"h={self.height})"
        )


# ---------------------------------------------------------------------------
# DetectedObject
# ---------------------------------------------------------------------------

@dataclass
class DetectedObject:
    """
    A single detected object and all of its calculated properties.

    Every spatial value is in pixels - these are image-based
    measurements only, not physical dimensions.  Physical-unit
    conversion happens in Phase 6/7 after camera calibration.

    Attributes
    ----------
    object_id : int
        Unique ID within the current frame (assigned by the engine,
        sequential from 0 in detection order).
    bbox : BoundingBox
        Axis-aligned bounding rectangle.
    contour : np.ndarray
        The accepted contour as returned by ``cv2.findContours``
        (an ``(N, 1, 2)`` int32 array).  Excluded from ``repr``
        to keep log output readable.
    contour_area : float
        Area enclosed by the contour, in pixels (``cv2.contourArea``).
        Distinct from the bounding-box area, which is always >= the
        contour area.
    perimeter : float
        Contour perimeter in pixels (``cv2.arcLength``).
    aspect_ratio : float
        Bounding-box width divided by bounding-box height.
    solidity : float
        Contour area divided by convex-hull area.  1.0 for convex
        shapes, lower for shapes with concavities.
    """

    object_id: int
    bbox: BoundingBox
    contour: np.ndarray = field(repr=False)
    contour_area: float
    perimeter: float
    aspect_ratio: float
    solidity: float

    @property
    def center_x(self) -> float:
        """Horizontal centre of the bounding box in pixels."""
        return self.bbox.center_x

    @property
    def center_y(self) -> float:
        """Vertical centre of the bounding box in pixels."""
        return self.bbox.center_y

    @property
    def bbox_width(self) -> int:
        """Bounding-box width in pixels."""
        return self.bbox.width

    @property
    def bbox_height(self) -> int:
        """Bounding-box height in pixels."""
        return self.bbox.height

    @property
    def bbox_area(self) -> int:
        """Bounding-box area in pixels (width * height)."""
        return self.bbox.area

    @property
    def extent(self) -> float:
        """Contour area as a fraction of bounding-box area, in [0, 1]."""
        if self.bbox_area == 0:
            return 0.0
        return float(self.contour_area / self.bbox_area)

    def as_dict(self) -> dict:
        """
        Return a JSON-serialisable summary of this object.

        The raw contour array is omitted; only the scalar properties
        are included.
        """
        return {
            "object_id": self.object_id,
            "bbox": self.bbox.as_tuple(),
            "center_x": self.center_x,
            "center_y": self.center_y,
            "bbox_width": self.bbox_width,
            "bbox_height": self.bbox_height,
            "bbox_area": self.bbox_area,
            "contour_area": self.contour_area,
            "perimeter": self.perimeter,
            "aspect_ratio": self.aspect_ratio,
            "solidity": self.solidity,
        }

    def __repr__(self) -> str:
        return (
            f"DetectedObject(id={self.object_id}, "
            f"bbox={self.bbox!r}, "
            f"contour_area={self.contour_area:.1f}, "
            f"perimeter={self.perimeter:.1f}, "
            f"aspect={self.aspect_ratio:.2f}, "
            f"solidity={self.solidity:.2f})"
        )


# ---------------------------------------------------------------------------
# DetectionStatus
# ---------------------------------------------------------------------------

@dataclass
class DetectionStatus:
    """
    Simple status summary of a detection run.

    Attributes
    ----------
    success : bool
        True when the detection pipeline ran to completion without
        raising an error (even when zero objects were found).
    message : str
        Human-readable summary, e.g. "3 objects detected" or
        "No contours found".
    """

    success: bool
    message: str


# ---------------------------------------------------------------------------
# DetectionResult
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    """
    Complete outcome of a single ``ContourDetector.detect`` call.

    Attributes
    ----------
    objects : list[DetectedObject]
        All accepted objects, in detection order.
    object_count : int
        Number of accepted objects (== ``len(objects)``).
    total_contours_found : int
        Number of raw contours extracted before filtering.
    total_contours_accepted : int
        Number of contours that survived filtering (==
        ``object_count``).
    processing_time_ms : float
        Wall-clock processing time in milliseconds.
    mask_shape : tuple
        ``(height, width)`` of the input binary mask.
    status : DetectionStatus
        Run summary.
    """

    objects: List[DetectedObject] = field(default_factory=list)
    object_count: int = 0
    total_contours_found: int = 0
    total_contours_accepted: int = 0
    processing_time_ms: float = 0.0
    mask_shape: Optional[tuple] = None
    status: DetectionStatus = field(
        default_factory=lambda: DetectionStatus(success=False, message="")
    )

    @property
    def image_shape(self) -> Optional[tuple]:
        """``(height, width)`` of the input mask - alias of ``mask_shape``."""
        return self.mask_shape

    def has_objects(self) -> bool:
        """Return True when at least one object was accepted."""
        return self.object_count > 0

    def get_object(self, object_id: int) -> Optional[DetectedObject]:
        """
        Return the object with the given ID, or ``None``.

        Parameters
        ----------
        object_id:
            Sequential ID assigned during detection.
        """
        for obj in self.objects:
            if obj.object_id == object_id:
                return obj
        return None

    def iter_contours(self):
        """Yield the raw contour arrays of all accepted objects."""
        for obj in self.objects:
            yield obj.contour

    def as_dict(self) -> dict:
        """Return a JSON-serialisable summary of the full result."""
        return {
            "object_count": self.object_count,
            "total_contours_found": self.total_contours_found,
            "total_contours_accepted": self.total_contours_accepted,
            "processing_time_ms": self.processing_time_ms,
            "mask_shape": (
                tuple(self.mask_shape) if self.mask_shape is not None else None
            ),
            "status": {
                "success": self.status.success,
                "message": self.status.message,
            },
            "objects": [obj.as_dict() for obj in self.objects],
        }

    def __repr__(self) -> str:
        return (
            f"DetectionResult(objects={self.object_count}, "
            f"found={self.total_contours_found}, "
            f"time={self.processing_time_ms:.2f}ms, "
            f"mask_shape={self.mask_shape})"
        )
