"""
database.repositories.session_repository
-----------------------------------------
CRUD and query operations for MeasurementSession records.
"""

import logging
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

from sqlalchemy import func
from sqlalchemy.orm import Session

from src.database.exceptions import DatabaseQueryError, DatabaseIntegrityError
from src.database.models import MeasurementSession, ObjectMeasurement

logger = logging.getLogger(__name__)


class SessionRepository:
    """
    Data-access layer for MeasurementSession records.
    
    Parameters
    ----------
    db_session : Session
        Active SQLAlchemy session. The repository does not manage the
        session lifecycle — the caller owns it.
    """

    def __init__(self, db_session: Session):
        self.db_session = db_session

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    def create_session(
        self,
        session_id: str,
        name: str,
        source_type: str,
        detection_method: str,
        total_objects: int = 0,
        measured_count: int = 0,
        failed_count: int = 0,
        source_path: Optional[str] = None,
        calibration_id: Optional[int] = None,
        processing_time_ms: Optional[float] = None,
        status: str = "complete",
        notes: Optional[str] = None,
    ) -> MeasurementSession:
        """
        Create and persist a new MeasurementSession.
        
        Returns
        -------
        MeasurementSession
            The newly created and persisted session.
        """
        try:
            session = MeasurementSession(
                session_id=session_id,
                name=name,
                created_at=datetime.utcnow(),
                source_type=source_type,
                source_path=source_path,
                detection_method=detection_method,
                calibration_id=calibration_id,
                total_objects=total_objects,
                measured_count=measured_count,
                failed_count=failed_count,
                processing_time_ms=processing_time_ms,
                status=status,
                notes=notes,
            )
            self.db_session.add(session)
            self.db_session.flush()
            logger.debug("Created session: %s", session_id)
            return session
        except Exception as e:
            logger.error("Failed to create session: %s", e)
            raise DatabaseIntegrityError(
                f"Cannot create session: {e}", cause=e
            ) from e

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_by_id(self, session_id: str) -> Optional[MeasurementSession]:
        """
        Retrieve a session by its session_id string.
        
        Parameters
        ----------
        session_id : str
            The unique session identifier.
        
        Returns
        -------
        MeasurementSession or None
        """
        try:
            return (
                self.db_session
                .query(MeasurementSession)
                .filter_by(session_id=session_id)
                .first()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve session {session_id}: {e}", cause=e
            ) from e

    def get_by_pk(self, pk: int) -> Optional[MeasurementSession]:
        """Retrieve a session by its integer primary key."""
        try:
            return (
                self.db_session
                .query(MeasurementSession)
                .filter_by(id=pk)
                .first()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve session pk={pk}: {e}", cause=e
            ) from e

    def list_all(
        self,
        page: int = 1,
        page_size: int = 50,
        sort_by: str = "created_at",
        sort_desc: bool = True,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Return a paginated list of all sessions.
        
        Parameters
        ----------
        page : int
            1-based page number.
        page_size : int
            Maximum number of results per page.
        sort_by : str
            Column name to sort by.
        sort_desc : bool
            If True, sort descending (newest first).
        
        Returns
        -------
        (list, total_count)
        """
        try:
            query = self.db_session.query(MeasurementSession)

            # Apply sorting
            column = getattr(MeasurementSession, sort_by, MeasurementSession.created_at)
            if sort_desc:
                query = query.order_by(column.desc())
            else:
                query = query.order_by(column.asc())

            total_count = query.count()
            offset = (max(1, page) - 1) * page_size
            results = query.offset(offset).limit(page_size).all()

            return results, total_count

        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot list sessions: {e}", cause=e
            ) from e

    def filter_sessions(
        self,
        name_query: Optional[str] = None,
        detection_method: Optional[str] = None,
        status: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        page: int = 1,
        page_size: int = 50,
        sort_desc: bool = True,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Filter sessions by multiple criteria.
        
        Parameters
        ----------
        name_query : str, optional
            Substring search on session name (case-insensitive).
        detection_method : str, optional
            Exact match on detection_method.
        status : str, optional
            Exact match on status.
        date_from : datetime, optional
            Include sessions created on or after this timestamp.
        date_to : datetime, optional
            Include sessions created on or before this timestamp.
        page : int
            1-based page number.
        page_size : int
            Maximum results per page.
        sort_desc : bool
            Newest first when True.
        
        Returns
        -------
        (list, total_count)
        """
        try:
            query = self.db_session.query(MeasurementSession)

            if name_query:
                query = query.filter(
                    MeasurementSession.name.ilike(f"%{name_query}%")
                )
            if detection_method:
                query = query.filter(
                    MeasurementSession.detection_method == detection_method
                )
            if status:
                query = query.filter(MeasurementSession.status == status)
            if date_from:
                query = query.filter(MeasurementSession.created_at >= date_from)
            if date_to:
                query = query.filter(MeasurementSession.created_at <= date_to)

            if sort_desc:
                query = query.order_by(MeasurementSession.created_at.desc())
            else:
                query = query.order_by(MeasurementSession.created_at.asc())

            total_count = query.count()
            offset = (max(1, page) - 1) * page_size
            results = query.offset(offset).limit(page_size).all()

            return results, total_count

        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot filter sessions: {e}", cause=e
            ) from e

    def get_session_measurements(
        self, session_id: str
    ) -> List[ObjectMeasurement]:
        """
        Retrieve all ObjectMeasurement records belonging to a session.
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        
        Returns
        -------
        List[ObjectMeasurement]
        """
        try:
            session = self.get_by_id(session_id)
            if session is None:
                return []
            return (
                self.db_session
                .query(ObjectMeasurement)
                .filter_by(session_fk=session.id)
                .all()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve measurements for session {session_id}: {e}",
                cause=e,
            ) from e

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update_session(
        self,
        session_id: str,
        updates: Dict[str, Any],
    ) -> bool:
        """
        Apply a dict of field updates to a session.
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        updates : dict
            Key-value pairs to update.
        
        Returns
        -------
        bool
            True if the session was found and updated.
        """
        try:
            session = self.get_by_id(session_id)
            if session is None:
                return False

            allowed = {
                "name", "status", "notes", "total_objects",
                "measured_count", "failed_count", "processing_time_ms",
            }
            for key, value in updates.items():
                if key in allowed:
                    setattr(session, key, value)
            return True

        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot update session {session_id}: {e}", cause=e
            ) from e

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session and all its related records (cascade).
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        
        Returns
        -------
        bool
            True if the session was found and deleted.
        """
        try:
            session = self.get_by_id(session_id)
            if session is None:
                logger.warning("Session not found for deletion: %s", session_id)
                return False

            self.db_session.delete(session)
            logger.info("Deleted session: %s", session_id)
            return True

        except Exception as e:
            raise DatabaseIntegrityError(
                f"Cannot delete session {session_id}: {e}", cause=e
            ) from e

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_total_count(self) -> int:
        """Return total number of sessions."""
        return self.db_session.query(func.count(MeasurementSession.id)).scalar() or 0

    def get_method_distribution(self) -> Dict[str, int]:
        """Return count of sessions per detection method."""
        try:
            rows = (
                self.db_session
                .query(
                    MeasurementSession.detection_method,
                    func.count(MeasurementSession.id),
                )
                .group_by(MeasurementSession.detection_method)
                .all()
            )
            return {method: count for method, count in rows}
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot get method distribution: {e}", cause=e
            ) from e
