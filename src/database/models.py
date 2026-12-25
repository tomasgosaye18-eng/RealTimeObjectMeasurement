"""
database.models
---------------
SQLAlchemy ORM models for Phase 10 data persistence.

These models define the full relational schema for the application.
All entities use proper primary keys, foreign keys, and indexes
for query performance.

Tables
------
measurement_sessions    — One session per detection/measurement run
object_measurements     — One row per detected and measured object
detection_records       — One row per raw detection (pre-measurement)
calibration_records     — Snapshot of calibration profiles at session time
report_records          — Generated report file metadata
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey,
    Index, Integer, String, Text, func,
)
from sqlalchemy.orm import DeclarativeBase, relationship


# ---------------------------------------------------------------------------
# ORM Base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""
    __allow_unmapped__ = True


# ---------------------------------------------------------------------------
# MeasurementSession
# ---------------------------------------------------------------------------

class MeasurementSession(Base):
    """
    One measurement session corresponds to a single detection/measurement
    run on an image, video frame, or webcam capture.
    
    Columns
    -------
    session_id          : str  — ULID-style unique identifier
    name                : str  — user-assigned session name
    created_at          : datetime — creation timestamp
    source_type         : str  — 'image' | 'video' | 'webcam'
    source_path         : str? — file path for image/video sources
    detection_method    : str  — 'contour' | 'yolo' | 'unknown'
    calibration_id      : str? — FK to calibration_records
    total_objects       : int  — total detected objects
    measured_count      : int  — successfully measured
    failed_count        : int  — failed measurements
    processing_time_ms  : float? — total processing duration
    status              : str  — 'active' | 'complete' | 'partial' | 'error'
    notes               : str? — optional freeform notes
    """

    __tablename__ = "measurement_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(64), unique=True, nullable=False, index=True)
    name = Column(String(256), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    source_type = Column(String(32), nullable=False, default="unknown")
    source_path = Column(String(1024), nullable=True)
    detection_method = Column(String(32), nullable=False, default="unknown")
    calibration_id = Column(
        Integer,
        ForeignKey("calibration_records.id", ondelete="SET NULL"),
        nullable=True,
    )
    total_objects = Column(Integer, nullable=False, default=0)
    measured_count = Column(Integer, nullable=False, default=0)
    failed_count = Column(Integer, nullable=False, default=0)
    processing_time_ms = Column(Float, nullable=True)
    status = Column(String(32), nullable=False, default="active")
    notes = Column(Text, nullable=True)

    # --- Relationships ---
    measurements: List["ObjectMeasurement"] = relationship(
        "ObjectMeasurement",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="select",
    )
    detections: List["DetectionRecord"] = relationship(
        "DetectionRecord",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="select",
    )
    calibration: Optional["CalibrationRecord"] = relationship(
        "CalibrationRecord",
        back_populates="sessions",
        lazy="select",
    )
    reports: List["ReportRecord"] = relationship(
        "ReportRecord",
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="select",
    )

    # --- Indexes ---
    __table_args__ = (
        Index("ix_ms_created_at", "created_at"),
        Index("ix_ms_detection_method", "detection_method"),
        Index("ix_ms_status", "status"),
    )

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable summary of this session."""
        return {
            "id": self.id,
            "session_id": self.session_id,
            "name": self.name,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "source_type": self.source_type,
            "source_path": self.source_path,
            "detection_method": self.detection_method,
            "calibration_id": self.calibration_id,
            "total_objects": self.total_objects,
            "measured_count": self.measured_count,
            "failed_count": self.failed_count,
            "processing_time_ms": self.processing_time_ms,
            "status": self.status,
            "notes": self.notes,
        }

    def __repr__(self) -> str:
        return (
            f"MeasurementSession(id={self.id}, "
            f"name={self.name!r}, "
            f"objects={self.total_objects}, "
            f"status={self.status!r})"
        )


# ---------------------------------------------------------------------------
# ObjectMeasurement
# ---------------------------------------------------------------------------

class ObjectMeasurement(Base):
    """
    Physical measurements for one detected object within a session.
    
    Preserves the distinction between contour-derived measurements
    (detection_method='contour') and YOLO bounding-box measurements
    (detection_method='yolo').  confidence is only populated for YOLO.
    """

    __tablename__ = "object_measurements"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_fk = Column(
        Integer,
        ForeignKey("measurement_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    object_id = Column(Integer, nullable=False)
    class_name = Column(String(128), nullable=True)
    detection_method = Column(String(32), nullable=False, default="unknown")

    # Physical dimensions (nullable — may be absent for failed measurements)
    width = Column(Float, nullable=True)
    height = Column(Float, nullable=True)
    area = Column(Float, nullable=True)
    perimeter = Column(Float, nullable=True)
    length_unit = Column(String(16), nullable=False, default="cm")
    area_unit = Column(String(16), nullable=False, default="cm2")

    # Pixel coordinates
    center_x_px = Column(Float, nullable=False, default=0.0)
    center_y_px = Column(Float, nullable=False, default=0.0)

    # Plane coordinates (perspective calibration only)
    center_x_plane = Column(Float, nullable=True)
    center_y_plane = Column(Float, nullable=True)

    # Measurement metadata
    measurement_method = Column(String(32), nullable=False, default="unknown")
    measurement_status = Column(String(32), nullable=False, default="failed")
    validation_messages = Column(Text, nullable=True)  # JSON list of strings

    # YOLO-specific
    detection_confidence = Column(Float, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # --- Relationships ---
    session: "MeasurementSession" = relationship(
        "MeasurementSession",
        back_populates="measurements",
    )

    # --- Indexes ---
    __table_args__ = (
        Index("ix_om_session_fk", "session_fk"),
        Index("ix_om_object_id", "object_id"),
        Index("ix_om_status", "measurement_status"),
        Index("ix_om_created_at", "created_at"),
    )

    def get_validation_messages(self) -> List[str]:
        """Deserialise the JSON-encoded validation messages list."""
        if not self.validation_messages:
            return []
        try:
            return json.loads(self.validation_messages)
        except (json.JSONDecodeError, TypeError):
            return []

    def set_validation_messages(self, messages: List[str]) -> None:
        """Serialise validation messages to JSON for storage."""
        self.validation_messages = json.dumps(list(messages))

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable summary of this measurement."""
        return {
            "id": self.id,
            "session_fk": self.session_fk,
            "object_id": self.object_id,
            "class_name": self.class_name,
            "detection_method": self.detection_method,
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
            "measurement_method": self.measurement_method,
            "measurement_status": self.measurement_status,
            "validation_messages": self.get_validation_messages(),
            "detection_confidence": self.detection_confidence,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return (
            f"ObjectMeasurement(id={self.id}, "
            f"obj={self.object_id}, "
            f"w={self.width}, h={self.height}, "
            f"status={self.measurement_status!r})"
        )


# ---------------------------------------------------------------------------
# DetectionRecord
# ---------------------------------------------------------------------------

class DetectionRecord(Base):
    """
    Raw detection output prior to measurement conversion.
    
    Stores bounding-box data and class information for all detected
    objects, regardless of whether measurement succeeded.
    """

    __tablename__ = "detection_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_fk = Column(
        Integer,
        ForeignKey("measurement_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    object_id = Column(Integer, nullable=False)
    class_id = Column(Integer, nullable=True)
    class_name = Column(String(128), nullable=True)
    confidence = Column(Float, nullable=True)

    # Bounding box (pixels)
    bbox_x = Column(Integer, nullable=False, default=0)
    bbox_y = Column(Integer, nullable=False, default=0)
    bbox_width = Column(Integer, nullable=False, default=0)
    bbox_height = Column(Integer, nullable=False, default=0)

    detection_method = Column(String(32), nullable=False, default="unknown")
    processing_time_ms = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # --- Relationships ---
    session: "MeasurementSession" = relationship(
        "MeasurementSession",
        back_populates="detections",
    )

    # --- Indexes ---
    __table_args__ = (
        Index("ix_dr_session_fk", "session_fk"),
        Index("ix_dr_class_name", "class_name"),
    )

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable summary of this detection."""
        return {
            "id": self.id,
            "session_fk": self.session_fk,
            "object_id": self.object_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox_x": self.bbox_x,
            "bbox_y": self.bbox_y,
            "bbox_width": self.bbox_width,
            "bbox_height": self.bbox_height,
            "detection_method": self.detection_method,
            "processing_time_ms": self.processing_time_ms,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return (
            f"DetectionRecord(id={self.id}, "
            f"obj={self.object_id}, "
            f"class={self.class_name!r}, "
            f"conf={self.confidence})"
        )


# ---------------------------------------------------------------------------
# CalibrationRecord
# ---------------------------------------------------------------------------

class CalibrationRecord(Base):
    """
    Snapshot of a calibration profile at the time it was associated
    with a measurement session.
    
    This enables historical reproducibility: even if the user later
    overwrites or deletes the calibration file on disk, measurement
    sessions still have a record of which calibration was used and
    its key parameters.
    """

    __tablename__ = "calibration_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    profile_id = Column(String(64), unique=True, nullable=False, index=True)
    name = Column(String(256), nullable=False)
    method = Column(String(32), nullable=False)
    unit = Column(String(16), nullable=False)
    pixels_per_unit = Column(Float, nullable=True)
    homography_json = Column(Text, nullable=True)   # JSON-encoded 3x3 matrix
    metadata_json = Column(Text, nullable=True)     # JSON-encoded extra metadata
    calibration_status = Column(String(32), nullable=False, default="valid")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # --- Relationships ---
    sessions: List["MeasurementSession"] = relationship(
        "MeasurementSession",
        back_populates="calibration",
    )

    # --- Indexes ---
    __table_args__ = (
        Index("ix_cr_profile_id", "profile_id"),
    )

    def get_homography(self):
        """Deserialise the stored homography matrix or return None."""
        if not self.homography_json:
            return None
        try:
            import numpy as np
            data = json.loads(self.homography_json)
            return np.array(data, dtype=float)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def get_metadata(self) -> Dict[str, Any]:
        """Deserialise the stored metadata dict or return {}."""
        if not self.metadata_json:
            return {}
        try:
            return json.loads(self.metadata_json)
        except (json.JSONDecodeError, TypeError):
            return {}

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable summary of this calibration record."""
        return {
            "id": self.id,
            "profile_id": self.profile_id,
            "name": self.name,
            "method": self.method,
            "unit": self.unit,
            "pixels_per_unit": self.pixels_per_unit,
            "homography_json": self.homography_json,
            "calibration_status": self.calibration_status,
            "metadata": self.get_metadata(),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return (
            f"CalibrationRecord(id={self.id}, "
            f"name={self.name!r}, "
            f"method={self.method!r}, "
            f"unit={self.unit!r})"
        )


# ---------------------------------------------------------------------------
# ReportRecord
# ---------------------------------------------------------------------------

class ReportRecord(Base):
    """
    Metadata for a generated report file.
    
    The actual file is stored on disk; this record tracks where it is,
    when it was generated, and in which format.
    """

    __tablename__ = "report_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_fk = Column(
        Integer,
        ForeignKey("measurement_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    report_name = Column(String(256), nullable=False)
    report_format = Column(String(16), nullable=False)   # 'pdf' | 'csv' | 'xlsx' | 'json'
    file_path = Column(String(1024), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    status = Column(String(32), nullable=False, default="generated")

    # --- Relationships ---
    session: "MeasurementSession" = relationship(
        "MeasurementSession",
        back_populates="reports",
    )

    # --- Indexes ---
    __table_args__ = (
        Index("ix_rr_session_fk", "session_fk"),
        Index("ix_rr_format", "report_format"),
    )

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable summary of this report record."""
        return {
            "id": self.id,
            "session_fk": self.session_fk,
            "report_name": self.report_name,
            "report_format": self.report_format,
            "file_path": self.file_path,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "status": self.status,
        }

    def __repr__(self) -> str:
        return (
            f"ReportRecord(id={self.id}, "
            f"name={self.report_name!r}, "
            f"format={self.report_format!r})"
        )
