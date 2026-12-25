"""
history.history_search
----------------------
Text-based search operations for measurement sessions.

HistorySearch provides specialized search functionality for finding
sessions by name, object ID, class name, and other text-based criteria.
"""

import logging
from typing import List, Tuple

from src.database.database_manager import DatabaseManager
from src.database.models import MeasurementSession, ObjectMeasurement, DetectionRecord
from src.database.repositories.session_repository import SessionRepository

logger = logging.getLogger(__name__)


class HistorySearch:
    """
    Text search operations for measurement history.
    
    Parameters
    ----------
    db_manager : DatabaseManager
        Initialized database manager.
    """

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def search_by_name(
        self,
        query: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Search sessions by name (case-insensitive substring match).
        
        Parameters
        ----------
        query : str
            Search string.
        page : int
            1-based page number.
        page_size : int
            Results per page.
        
        Returns
        -------
        (list[MeasurementSession], total_count)
        """
        if not query or not query.strip():
            return [], 0

        try:
            with self.db_manager.session_scope() as db_session:
                repo = SessionRepository(db_session)
                return repo.filter_sessions(
                    name_query=query.strip(),
                    page=page,
                    page_size=page_size,
                )
        except Exception as e:
            logger.error("Search by name failed: %s", e)
            return [], 0

    def search_by_object_id(
        self,
        object_id: int,
    ) -> List[MeasurementSession]:
        """
        Find all sessions that contain a specific object ID.
        
        Parameters
        ----------
        object_id : int
            Object ID to search for.
        
        Returns
        -------
        list[MeasurementSession]
            Sessions containing at least one measurement with this object_id.
        """
        try:
            with self.db_manager.session_scope() as db_session:
                # Find all measurements with this object_id
                measurements = (
                    db_session
                    .query(ObjectMeasurement)
                    .filter_by(object_id=object_id)
                    .all()
                )

                # Extract unique session foreign keys
                session_fks = set(m.session_fk for m in measurements)

                # Retrieve sessions
                sessions = (
                    db_session
                    .query(MeasurementSession)
                    .filter(MeasurementSession.id.in_(session_fks))
                    .order_by(MeasurementSession.created_at.desc())
                    .all()
                )

                return sessions

        except Exception as e:
            logger.error("Search by object ID failed: %s", e)
            return []

    def search_by_class_name(
        self,
        class_name: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Find sessions that contain detections of a specific class.
        
        Parameters
        ----------
        class_name : str
            Class name to search for (e.g., "person", "car").
        page : int
            1-based page number.
        page_size : int
            Results per page.
        
        Returns
        -------
        (list[MeasurementSession], total_count)
        """
        if not class_name or not class_name.strip():
            return [], 0

        try:
            with self.db_manager.session_scope() as db_session:
                # Find all detection records with this class
                detections = (
                    db_session
                    .query(DetectionRecord)
                    .filter_by(class_name=class_name.strip())
                    .all()
                )

                # Extract unique session foreign keys
                session_fks = set(d.session_fk for d in detections)
                total_count = len(session_fks)

                if total_count == 0:
                    return [], 0

                # Retrieve paginated sessions
                offset = (max(1, page) - 1) * page_size
                sessions = (
                    db_session
                    .query(MeasurementSession)
                    .filter(MeasurementSession.id.in_(session_fks))
                    .order_by(MeasurementSession.created_at.desc())
                    .offset(offset)
                    .limit(page_size)
                    .all()
                )

                return sessions, total_count

        except Exception as e:
            logger.error("Search by class name failed: %s", e)
            return [], 0

    def search_by_session_id(
        self,
        session_id: str,
    ) -> MeasurementSession | None:
        """
        Find a session by its exact session_id.
        
        Parameters
        ----------
        session_id : str
            The unique session identifier.
        
        Returns
        -------
        MeasurementSession or None
        """
        try:
            with self.db_manager.session_scope() as db_session:
                repo = SessionRepository(db_session)
                return repo.get_by_id(session_id)
        except Exception as e:
            logger.error("Search by session ID failed: %s", e)
            return None

    def search_calibrated_sessions(
        self,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Return all sessions that used a calibration profile.
        
        Parameters
        ----------
        page : int
            1-based page number.
        page_size : int
            Results per page.
        
        Returns
        -------
        (list[MeasurementSession], total_count)
        """
        try:
            with self.db_manager.session_scope() as db_session:
                query = (
                    db_session
                    .query(MeasurementSession)
                    .filter(MeasurementSession.calibration_id.isnot(None))
                    .order_by(MeasurementSession.created_at.desc())
                )

                total_count = query.count()
                offset = (max(1, page) - 1) * page_size
                sessions = query.offset(offset).limit(page_size).all()

                return sessions, total_count

        except Exception as e:
            logger.error("Search calibrated sessions failed: %s", e)
            return [], 0

    def search_uncalibrated_sessions(
        self,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Return all sessions without calibration.
        
        Parameters
        ----------
        page : int
            1-based page number.
        page_size : int
            Results per page.
        
        Returns
        -------
        (list[MeasurementSession], total_count)
        """
        try:
            with self.db_manager.session_scope() as db_session:
                query = (
                    db_session
                    .query(MeasurementSession)
                    .filter(MeasurementSession.calibration_id.is_(None))
                    .order_by(MeasurementSession.created_at.desc())
                )

                total_count = query.count()
                offset = (max(1, page) - 1) * page_size
                sessions = query.offset(offset).limit(page_size).all()

                return sessions, total_count

        except Exception as e:
            logger.error("Search uncalibrated sessions failed: %s", e)
            return [], 0
