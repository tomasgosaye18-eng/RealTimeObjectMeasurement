"""
history.history_manager
------------------------
Core history management operations: retrieve, delete, and detail views.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from src.database.database_manager import DatabaseManager
from src.database.exceptions import DatabaseError, DatabaseIntegrityError
from src.database.models import (
    CalibrationRecord,
    DetectionRecord,
    MeasurementSession,
    ObjectMeasurement,
    ReportRecord,
)
from src.database.repositories.session_repository import SessionRepository

logger = logging.getLogger(__name__)


class HistoryManager:
    """
    Core operations for measurement session history.
    
    Provides retrieve, delete, and detailed view operations.
    
    Parameters
    ----------
    db_manager : DatabaseManager
        Initialized database manager.
    """

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def get_all_sessions(
        self,
        page: int = 1,
        page_size: int = 50,
        sort_desc: bool = True,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Retrieve a paginated list of all measurement sessions.
        
        Parameters
        ----------
        page : int
            1-based page number.
        page_size : int
            Results per page.
        sort_desc : bool
            Newest first when True.
        
        Returns
        -------
        (list[MeasurementSession], total_count)
        """
        try:
            with self.db_manager.session_scope() as db_session:
                repo = SessionRepository(db_session)
                return repo.list_all(
                    page=page,
                    page_size=page_size,
                    sort_desc=sort_desc,
                )
        except Exception as e:
            logger.error("Failed to retrieve sessions: %s", e)
            return [], 0

    def get_session_detail(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve full detail for a single session, including all related records.
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        
        Returns
        -------
        dict or None
            Structured dict with session, measurements, detections, and
            calibration info. None if not found.
        """
        try:
            with self.db_manager.session_scope() as db_session:
                session = (
                    db_session
                    .query(MeasurementSession)
                    .filter_by(session_id=session_id)
                    .first()
                )

                if session is None:
                    return None

                # Retrieve related records
                measurements = (
                    db_session
                    .query(ObjectMeasurement)
                    .filter_by(session_fk=session.id)
                    .order_by(ObjectMeasurement.object_id)
                    .all()
                )

                detections = (
                    db_session
                    .query(DetectionRecord)
                    .filter_by(session_fk=session.id)
                    .order_by(DetectionRecord.object_id)
                    .all()
                )

                calibration = None
                if session.calibration_id is not None:
                    calibration = (
                        db_session
                        .query(CalibrationRecord)
                        .filter_by(id=session.calibration_id)
                        .first()
                    )

                reports = (
                    db_session
                    .query(ReportRecord)
                    .filter_by(session_fk=session.id)
                    .all()
                )

                return {
                    "session": session.as_dict(),
                    "measurements": [m.as_dict() for m in measurements],
                    "detections": [d.as_dict() for d in detections],
                    "calibration": calibration.as_dict() if calibration else None,
                    "reports": [r.as_dict() for r in reports],
                    "summary": {
                        "total_objects": session.total_objects,
                        "measured_count": session.measured_count,
                        "failed_count": session.failed_count,
                        "has_detections": len(detections) > 0,
                        "has_calibration": calibration is not None,
                        "has_reports": len(reports) > 0,
                    },
                }

        except Exception as e:
            logger.error("Failed to get session detail: %s", e)
            return None

    def get_measurement_detail(
        self, measurement_id: int
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve full detail for a single ObjectMeasurement.
        
        Parameters
        ----------
        measurement_id : int
            Primary key of the measurement.
        
        Returns
        -------
        dict or None
        """
        try:
            with self.db_manager.session_scope() as db_session:
                measurement = (
                    db_session
                    .query(ObjectMeasurement)
                    .filter_by(id=measurement_id)
                    .first()
                )
                return measurement.as_dict() if measurement else None
        except Exception as e:
            logger.error("Failed to get measurement detail: %s", e)
            return None

    def delete_session(self, session_id: str) -> Tuple[bool, str]:
        """
        Delete a session and all its related records.
        
        Parameters
        ----------
        session_id : str
            The session identifier to delete.
        
        Returns
        -------
        (success: bool, message: str)
            success is True if the session was found and deleted.
            message describes the outcome.
        
        Note
        ----
        This does NOT delete original user image files. It only removes
        database records and application-generated report files.
        """
        try:
            with self.db_manager.session_scope() as db_session:
                session = (
                    db_session
                    .query(MeasurementSession)
                    .filter_by(session_id=session_id)
                    .first()
                )

                if session is None:
                    return False, f"Session not found: {session_id}"

                session_name = session.name
                db_session.delete(session)
                # Cascades to ObjectMeasurement, DetectionRecord, ReportRecord

                logger.info(
                    "Deleted session '%s' (ID: %s)", session_name, session_id
                )
                return True, f"Session '{session_name}' deleted successfully."

        except Exception as e:
            logger.error("Failed to delete session %s: %s", session_id, e)
            return (
                False,
                f"Failed to delete session: {e}",
            )

    def delete_multiple_sessions(
        self, session_ids: List[str]
    ) -> Tuple[int, int, List[str]]:
        """
        Delete multiple sessions at once.
        
        Parameters
        ----------
        session_ids : list[str]
            Session identifiers to delete.
        
        Returns
        -------
        (deleted_count, failed_count, error_messages)
        """
        deleted = 0
        failed = 0
        errors: List[str] = []

        for session_id in session_ids:
            success, message = self.delete_session(session_id)
            if success:
                deleted += 1
            else:
                failed += 1
                errors.append(message)

        return deleted, failed, errors

    def get_total_session_count(self) -> int:
        """Return total number of stored sessions."""
        try:
            with self.db_manager.session_scope() as db_session:
                return (
                    db_session.query(MeasurementSession).count()
                )
        except Exception as e:
            logger.error("Failed to count sessions: %s", e)
            return 0

    def session_exists(self, session_id: str) -> bool:
        """Return True if the session exists in the database."""
        try:
            with self.db_manager.session_scope() as db_session:
                return (
                    db_session
                    .query(MeasurementSession)
                    .filter_by(session_id=session_id)
                    .count() > 0
                )
        except Exception:
            return False

    def get_recent_sessions(
        self,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Return the most recent sessions as summary dicts.
        
        Parameters
        ----------
        limit : int
            Maximum number of sessions to return.
        
        Returns
        -------
        list[dict]
        """
        try:
            with self.db_manager.session_scope() as db_session:
                sessions = (
                    db_session
                    .query(MeasurementSession)
                    .order_by(MeasurementSession.created_at.desc())
                    .limit(limit)
                    .all()
                )
                return [s.as_dict() for s in sessions]
        except Exception as e:
            logger.error("Failed to get recent sessions: %s", e)
            return []
