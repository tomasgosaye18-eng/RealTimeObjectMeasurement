"""
measurement.measurement_result
-------------------------------
Structured, JSON-serialisable result models for Phase 7.

These dataclasses form the contract between the measurement engine and
all downstream consumers (Phase 9 GUI, Phase 10 data logger).  They
contain no measurement logic, no calibration logic, and no
visualisation code.

Structures
----------
MeasurementStatus
    Enumeration of per-object measurement outcome states.
ObjectMeasurement
    Physical measurements for a single detected object.
MeasurementResult
    Aggregate result of one ``MeasurementEngine.measure`` call,
    covering all objects in a single frame.

Serialisation
-------------
Both ``ObjectMeasurement.as_dict()`` and ``MeasurementResult.as_dict()``
return plain Python dicts whose values are JSON-compatible scalars,
lists, or nested dicts.  Phase 10 can pass the outer ``as_dict()``
directly to ``json.dumps``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Status enum
# ---------------------------------------------------------------------------

class MeasurementStatus(str, Enum):
    """Outcome state of a per-object measurement attempt."""

    SUCCESS = "success"
    """All requested measurements were computed successfully."""

    PARTIAL = "partial"
    """At least one measurement value was computed but others failed."""

    FAILED = "failed"
    """No physical measurements could be computed for this object."""

    CALIBRATION_REQUIRED = "calibration_required"
    """
    Measurement was not attempted because no valid calibration profile
    is available.  This is not an error in the detection result.
    """

    def __str__(self) -> str:  # pragma: no cover
        return self.value


# ---------------------------------------------------------------------------
# Per-object result
# ---------------------------------------------------------------------------

@dataclass
class ObjectMeasurement:
    """
    Physical measurements for one detected object.

    Every spatial value is expressed in ``length_unit`` for linear
    measurements and ``area_unit`` for area.  Values that could not be
    computed are ``None``; the ``status`` field and ``validation_messages``
    explain why.

    All pixel fields (``center_x_px``, ``center_y_px``) are preserved
    for downstream visualisation without requiring access to the
    original detection result.

    Attributes
    ----------
    object_id : int
        Object ID from the Phase 5 ``DetectedObject.object_id``.
    width : float, optional
        Real-world width of the object, in ``length_unit``.
    height : float, optional
        Real-world height of the object, in ``length_unit``.
    area : float, optional
        Real-world area of the object, in ``area_unit``.
    perimeter : float, optional
        Real-world perimeter of the object, in ``length_unit``.
    length_unit : str
        Physical unit for linear measurements (``mm``, ``cm``, ``m``, ``in``).
    area_unit : str
        Physical unit for area (``mm2``, ``cm2``, ``m2``, ``in2``).
    center_x_px : float
        Horizontal centre of the bounding box in pixels.
    center_y_px : float
        Vertical centre of the bounding box in pixels.
    center_x_plane : float, optional
        Horizontal centre in calibrated-plane coordinates (perspective
        calibration only).
    center_y_plane : float, optional
        Vertical centre in calibrated-plane coordinates (perspective
        calibration only).
    calibration_profile_id : str, optional
        ID of the calibration profile used for this measurement.
    measurement_method : str
        ``"scale"`` or ``"perspective"``.
    status : MeasurementStatus
        Overall outcome of the measurement attempt.
    validation_messages : list[str]
        Any warnings or error descriptions produced during validation
        and calculation.
    timestamp : str
        ISO-8601 timestamp of this measurement.
    """

    object_id: int
    width: Optional[float] = None
    height: Optional[float] = None
    area: Optional[float] = None
    perimeter: Optional[float] = None
    length_unit: str = "cm"
    area_unit: str = "cm2"
    center_x_px: float = 0.0
    center_y_px: float = 0.0
    center_x_plane: Optional[float] = None
    center_y_plane: Optional[float] = None
    calibration_profile_id: Optional[str] = None
    measurement_method: str = "unknown"
    status: MeasurementStatus = MeasurementStatus.FAILED
    validation_messages: List[str] = field(default_factory=list)
    timestamp: str = field(
        default_factory=lambda: datetime.now().isoformat()
    )

    # ------------------------------------------------------------------
    # Convenience queries
    # ------------------------------------------------------------------

    @property
    def is_successful(self) -> bool:
        """True when status is SUCCESS or PARTIAL."""
        return self.status in (
            MeasurementStatus.SUCCESS, MeasurementStatus.PARTIAL
        )

    @property
    def has_all_measurements(self) -> bool:
        """True when width, height, area, and perimeter are all present."""
        return all(
            v is not None and math.isfinite(v)
            for v in (self.width, self.height, self.area, self.perimeter)
        )

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable summary of this measurement."""
        return {
            "object_id": self.object_id,
            "width": self.width,
            "height": self.height,
            "area": self.area,
            "perimeter": self.perimeter,
            "length_unit": self.length_unit,
            "area_unit": self.area_unit,
            "center_x_px": self.center_x_px,
            "center_y_px": self.center_y_px,
            "center_x_plane": self.center_x_plane,
            "center_y_plane": self.center_y_plane,
            "calibration_profile_id": self.calibration_profile_id,
            "measurement_method": self.measurement_method,
            "status": self.status.value,
            "validation_messages": list(self.validation_messages),
            "timestamp": self.timestamp,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise to a JSON string."""
        return json.dumps(self.as_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObjectMeasurement":
        """Reconstruct an ObjectMeasurement from its dict representation."""
        return cls(
            object_id=int(data["object_id"]),
            width=data.get("width"),
            height=data.get("height"),
            area=data.get("area"),
            perimeter=data.get("perimeter"),
            length_unit=str(data.get("length_unit", "cm")),
            area_unit=str(data.get("area_unit", "cm2")),
            center_x_px=float(data.get("center_x_px", 0.0)),
            center_y_px=float(data.get("center_y_px", 0.0)),
            center_x_plane=data.get("center_x_plane"),
            center_y_plane=data.get("center_y_plane"),
            calibration_profile_id=data.get("calibration_profile_id"),
            measurement_method=str(data.get("measurement_method", "unknown")),
            status=MeasurementStatus(data.get("status", "failed")),
            validation_messages=list(data.get("validation_messages", [])),
            timestamp=str(
                data.get("timestamp", datetime.now().isoformat())
            ),
        )

    def __repr__(self) -> str:
        return (
            f"ObjectMeasurement(id={self.object_id}, "
            f"w={self.width}, h={self.height}, "
            f"area={self.area}, status={self.status.value})"
        )


# ---------------------------------------------------------------------------
# Aggregate result
# ---------------------------------------------------------------------------

@dataclass
class MeasurementResult:
    """
    Complete outcome of one ``MeasurementEngine.measure`` call.

    Attributes
    ----------
    measurements : list[ObjectMeasurement]
        Per-object results, in the same order as the input
        ``DetectionResult.objects``.
    total_objects : int
        Total number of objects that were submitted for measurement.
    successful_count : int
        Number of objects whose measurement status is SUCCESS or
        PARTIAL.
    failed_count : int
        Number of objects whose measurement status is FAILED or
        CALIBRATION_REQUIRED.
    calibration_profile_id : str, optional
        ID of the active calibration profile used for this batch.
    processing_time_ms : float
        Wall-clock time for the full batch, in milliseconds.
    timestamp : str
        ISO-8601 timestamp of this result batch.
    """

    measurements: List[ObjectMeasurement] = field(default_factory=list)
    total_objects: int = 0
    successful_count: int = 0
    failed_count: int = 0
    calibration_profile_id: Optional[str] = None
    processing_time_ms: float = 0.0
    timestamp: str = field(
        default_factory=lambda: datetime.now().isoformat()
    )

    # ------------------------------------------------------------------
    # Convenience queries
    # ------------------------------------------------------------------

    def has_measurements(self) -> bool:
        """True when at least one successful measurement exists."""
        return self.successful_count > 0

    def get_measurement(
        self, object_id: int
    ) -> Optional[ObjectMeasurement]:
        """Return the measurement for a specific object ID, or None."""
        for m in self.measurements:
            if m.object_id == object_id:
                return m
        return None

    def successful_measurements(self) -> List[ObjectMeasurement]:
        """Return only the measurements with SUCCESS or PARTIAL status."""
        return [m for m in self.measurements if m.is_successful]

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable summary of the full result."""
        return {
            "total_objects": self.total_objects,
            "successful_count": self.successful_count,
            "failed_count": self.failed_count,
            "calibration_profile_id": self.calibration_profile_id,
            "processing_time_ms": self.processing_time_ms,
            "timestamp": self.timestamp,
            "measurements": [m.as_dict() for m in self.measurements],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialise to a JSON string."""
        return json.dumps(self.as_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MeasurementResult":
        """Reconstruct a MeasurementResult from its dict representation."""
        measurements = [
            ObjectMeasurement.from_dict(m)
            for m in data.get("measurements", [])
        ]
        return cls(
            measurements=measurements,
            total_objects=int(data.get("total_objects", len(measurements))),
            successful_count=int(data.get("successful_count", 0)),
            failed_count=int(data.get("failed_count", 0)),
            calibration_profile_id=data.get("calibration_profile_id"),
            processing_time_ms=float(data.get("processing_time_ms", 0.0)),
            timestamp=str(
                data.get("timestamp", datetime.now().isoformat())
            ),
        )

    def __repr__(self) -> str:
        return (
            f"MeasurementResult(total={self.total_objects}, "
            f"ok={self.successful_count}, "
            f"failed={self.failed_count}, "
            f"time={self.processing_time_ms:.2f}ms)"
        )
