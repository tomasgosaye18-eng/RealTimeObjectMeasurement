"""
database
--------
Phase 10 — Data persistence layer using SQLAlchemy.

This package provides structured, persistent storage for measurement
sessions, object measurements, detection records, and calibration
profile references. All data is stored in a SQLite database with
proper relational integrity.

Public API
----------
DatabaseManager
    Main entry point for database initialization and connection management.
SessionRepository
    CRUD operations for measurement sessions.
MeasurementRepository
    CRUD operations for object measurements.
DetectionRepository
    CRUD operations for detection records.
CalibrationRepository
    CRUD operations for calibration profile references.
MeasurementSession, ObjectMeasurement, DetectionRecord, CalibrationRecord
    SQLAlchemy ORM models.
DatabaseError, DatabaseConnectionError, DatabaseIntegrityError
    Custom exception hierarchy.

Usage
-----
    from src.database import DatabaseManager, SessionRepository

    db_manager = DatabaseManager()
    db_manager.initialize()

    with db_manager.session_scope() as session:
        repo = SessionRepository(session)
        measurement_session = repo.create_session(
            name="Test Session",
            source_type="image",
            detection_method="yolo"
        )
"""

from src.database.database_manager import DatabaseManager
from src.database.models import (
    MeasurementSession,
    ObjectMeasurement,
    DetectionRecord,
    CalibrationRecord,
)
from src.database.repositories.session_repository import SessionRepository
from src.database.repositories.measurement_repository import MeasurementRepository
from src.database.repositories.detection_repository import DetectionRepository
from src.database.repositories.calibration_repository import CalibrationRepository
from src.database.exceptions import (
    DatabaseError,
    DatabaseConnectionError,
    DatabaseIntegrityError,
    DatabaseQueryError,
)

__all__ = [
    # Manager
    "DatabaseManager",
    # Models
    "MeasurementSession",
    "ObjectMeasurement",
    "DetectionRecord",
    "CalibrationRecord",
    # Repositories
    "SessionRepository",
    "MeasurementRepository",
    "DetectionRepository",
    "CalibrationRepository",
    # Exceptions
    "DatabaseError",
    "DatabaseConnectionError",
    "DatabaseIntegrityError",
    "DatabaseQueryError",
]
