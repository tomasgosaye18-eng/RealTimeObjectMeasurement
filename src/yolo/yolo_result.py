"""
yolo.yolo_result
----------------
Data structures for YOLO detection results.

These dataclasses form the contract between the YOLO detector and all
downstream consumers (visualization, measurement integration, comparison).
They follow the same design pattern as DetectionResult from Phase 5.

All spatial values are in image pixels.  Physical-unit conversion
happens later via Phase 6/7 calibration and measurement.

Structures
----------
YOLODetection
    A single detected object with class label, confidence, and bounding box.
YOLOResult
    Complete outcome of a single YOLO inference call.

Usage
-----
    from src.yolo import YOLODetector

    detector = YOLODetector()
    result = detector.detect(image)

    for detection in result.detections:
        print(f"{detection.class_name}: {detection.confidence:.2f}")
        print(f"  Bbox: ({detection.x}, {detection.y}, "
              f"{detection.width}, {detection.height})")
    print(f"Total detections: {result.detection_count}")
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# YOLODetection
# ---------------------------------------------------------------------------

@dataclass
class YOLODetection:
    """
    A single object detected by YOLO.

    All coordinates follow OpenCV conventions: origin is the top-left
    corner, x increases rightwards, y increases downwards.

    Attributes
    ----------
    object_id : int
        Sequential ID within the current frame (assigned by the detector,
        starting from 0 in detection order).
    class_id : int
        Numeric class ID from the YOLO model (e.g., 0 = person in COCO).
    class_name : str
        Human-readable class label (e.g., "person", "car").
    confidence : float
        Detection confidence score in [0.0, 1.0].
    x : int
        Bounding-box left-edge x coordinate (top-left corner).
    y : int
        Bounding-box top-edge y coordinate (top-left corner).
    width : int
        Bounding-box width in pixels.
    height : int
        Bounding-box height in pixels.
    """

    object_id: int
    class_id: int
    class_name: str
    confidence: float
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
    def x2(self) -> int:
        """Right-edge x coordinate (exclusive)."""
        return self.x + self.width

    @property
    def y2(self) -> int:
        """Bottom-edge y coordinate (exclusive)."""
        return self.y + self.height

    @property
    def area(self) -> int:
        """Bounding-box area in pixels (width * height)."""
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        """Width divided by height."""
        if self.height == 0:
            return 0.0
        return float(self.width) / float(self.height)

    def as_tuple(self) -> Tuple[int, int, int, int]:
        """Return ``(x, y, width, height)`` for OpenCV compatibility."""
        return (self.x, self.y, self.width, self.height)

    def as_xyxy(self) -> Tuple[int, int, int, int]:
        """Return ``(x1, y1, x2, y2)`` for drawing functions."""
        return (self.x, self.y, self.x2, self.y2)

    def as_dict(self) -> dict:
        """
        Return a JSON-serialisable summary of this detection.

        Returns
        -------
        dict
            All fields plus computed properties (center_x, center_y, area,
            aspect_ratio).
        """
        return {
            "object_id": self.object_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "center_x": self.center_x,
            "center_y": self.center_y,
            "x2": self.x2,
            "y2": self.y2,
            "area": self.area,
            "aspect_ratio": self.aspect_ratio,
        }

    def __repr__(self) -> str:
        return (
            f"YOLODetection(id={self.object_id}, "
            f"class='{self.class_name}', "
            f"conf={self.confidence:.3f}, "
            f"bbox=({self.x},{self.y},{self.width},{self.height}))"
        )


# ---------------------------------------------------------------------------
# YOLOResult
# ---------------------------------------------------------------------------

@dataclass
class YOLOResult:
    """
    Complete outcome of a single YOLO inference call.

    Attributes
    ----------
    detections : List[YOLODetection]
        All detected objects after confidence and class filtering.
    detection_count : int
        Number of detections (== ``len(detections)``).
    model_name : str
        Model identifier (e.g., "yolov8n", "yolov8s") when available.
    inference_device : str
        Device used for inference ("cpu", "cuda", "cuda:0", etc.).
    inference_time_ms : float
        Wall-clock inference time in milliseconds (model forward pass only).
    total_time_ms : float
        Total processing time including pre/post-processing in milliseconds.
    image_shape : Optional[Tuple[int, int]]
        ``(height, width)`` of the input image.
    success : bool
        True when inference completed without errors (even if zero detections).
    message : str
        Human-readable status message.
    """

    detections: List[YOLODetection] = field(default_factory=list)
    detection_count: int = 0
    model_name: str = "unknown"
    inference_device: str = "unknown"
    inference_time_ms: float = 0.0
    total_time_ms: float = 0.0
    image_shape: Optional[Tuple[int, int]] = None
    success: bool = False
    message: str = ""

    def has_detections(self) -> bool:
        """Return True when at least one detection is present."""
        return self.detection_count > 0

    def get_detection(self, object_id: int) -> Optional[YOLODetection]:
        """
        Return the detection with the given ID, or None.

        Parameters
        ----------
        object_id : int
            Sequential ID assigned during detection.

        Returns
        -------
        YOLODetection or None
        """
        for det in self.detections:
            if det.object_id == object_id:
                return det
        return None

    def filter_by_class(self, class_name: str) -> List[YOLODetection]:
        """
        Return all detections matching the given class name.

        Parameters
        ----------
        class_name : str
            Class label to filter by (case-sensitive).

        Returns
        -------
        List[YOLODetection]
            All detections with matching class_name.
        """
        return [det for det in self.detections if det.class_name == class_name]

    def filter_by_class_id(self, class_id: int) -> List[YOLODetection]:
        """
        Return all detections matching the given class ID.

        Parameters
        ----------
        class_id : int
            Numeric class ID.

        Returns
        -------
        List[YOLODetection]
            All detections with matching class_id.
        """
        return [det for det in self.detections if det.class_id == class_id]

    def get_class_names(self) -> List[str]:
        """Return unique class names present in this result (sorted)."""
        return sorted(set(det.class_name for det in self.detections))

    def get_class_counts(self) -> dict:
        """
        Return a dict mapping class_name → count.

        Returns
        -------
        dict
            ``{"person": 3, "car": 2}``
        """
        counts = {}
        for det in self.detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return counts

    def as_dict(self) -> dict:
        """Return a JSON-serialisable summary of the full result."""
        return {
            "detection_count": self.detection_count,
            "model_name": self.model_name,
            "inference_device": self.inference_device,
            "inference_time_ms": self.inference_time_ms,
            "total_time_ms": self.total_time_ms,
            "image_shape": (
                tuple(self.image_shape) if self.image_shape is not None else None
            ),
            "success": self.success,
            "message": self.message,
            "detections": [det.as_dict() for det in self.detections],
            "class_names": self.get_class_names(),
            "class_counts": self.get_class_counts(),
        }

    def to_json(self, indent: int = 2) -> str:
        """
        Serialize the result to a JSON string.

        Parameters
        ----------
        indent : int, optional
            JSON indentation level (default: 2).

        Returns
        -------
        str
            JSON representation.
        """
        return json.dumps(self.as_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict) -> YOLOResult:
        """
        Reconstruct a YOLOResult from a dict (inverse of as_dict()).

        Parameters
        ----------
        data : dict
            Dictionary returned by ``as_dict()``.

        Returns
        -------
        YOLOResult
        """
        detections = [
            YOLODetection(
                object_id=d["object_id"],
                class_id=d["class_id"],
                class_name=d["class_name"],
                confidence=d["confidence"],
                x=d["x"],
                y=d["y"],
                width=d["width"],
                height=d["height"],
            )
            for d in data.get("detections", [])
        ]
        return cls(
            detections=detections,
            detection_count=data.get("detection_count", len(detections)),
            model_name=data.get("model_name", "unknown"),
            inference_device=data.get("inference_device", "unknown"),
            inference_time_ms=data.get("inference_time_ms", 0.0),
            total_time_ms=data.get("total_time_ms", 0.0),
            image_shape=tuple(data["image_shape"]) if data.get("image_shape") else None,
            success=data.get("success", False),
            message=data.get("message", ""),
        )

    def __repr__(self) -> str:
        return (
            f"YOLOResult(detections={self.detection_count}, "
            f"model='{self.model_name}', "
            f"device='{self.inference_device}', "
            f"time={self.inference_time_ms:.2f}ms)"
        )
