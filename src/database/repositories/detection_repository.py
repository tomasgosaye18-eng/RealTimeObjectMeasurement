"""
database.repositories.detection_repository
-------------------------------------------
CRUD and query operations for DetectionRecord records.
"""

import logging
from typing import List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from src.database.exceptions import DatabaseQueryError
from src.database.models import DetectionRecord

logger = logging.getLogger(__name__)


class DetectionRepository:
    """
    Data-access layer for DetectionRecord records.
    
    Parameters
    ----------
    db_session : Session
        Active SQLAlchemy session.
    """

    def __init__(self, db_session: Session):
        self.db_session = db_session

    def get_by_id(self, detection_id: int) -> Optional[DetectionRecord]:
        """Retrieve a detection by its primary key."""
        try:
            return (
                self.db_session
                .query(DetectionRecord)
                .filter_by(id=detection_id)
                .first()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve detection {detection_id}: {e}", cause=e
            ) from e

    def get_by_session_fk(self, session_fk: int) -> List[DetectionRecord]:
        """Return all detections belonging to a session."""
        try:
            return (
                self.db_session
                .query(DetectionRecord)
                .filter_by(session_fk=session_fk)
                .order_by(DetectionRecord.object_id)
                .all()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve detections for session fk={session_fk}: {e}",
                cause=e,
            ) from e

    def get_by_class_name(
        self, session_fk: int, class_name: str
    ) -> List[DetectionRecord]:
        """Return all detections of a specific class within a session."""
        try:
            return (
                self.db_session
                .query(DetectionRecord)
                .filter_by(session_fk=session_fk, class_name=class_name)
                .all()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve detections for class {class_name}: {e}", cause=e
            ) from e

    def get_total_count(self) -> int:
        """Return total number of detections across all sessions."""
        return self.db_session.query(func.count(DetectionRecord.id)).scalar() or 0

    def get_class_distribution(self, session_fk: Optional[int] = None) -> dict:
        """
        Return count of detections per class.
        
        Parameters
        ----------
        session_fk : int, optional
            If provided, limit to one session. Otherwise, all sessions.
        
        Returns
        -------
        dict
            {class_name: count}
        """
        try:
            query = (
                self.db_session
                .query(
                    DetectionRecord.class_name,
                    func.count(DetectionRecord.id),
                )
                .filter(DetectionRecord.class_name.isnot(None))
            )

            if session_fk is not None:
                query = query.filter_by(session_fk=session_fk)

            query = query.group_by(DetectionRecord.class_name)
            rows = query.all()

            return {class_name: count for class_name, count in rows}

        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot compute class distribution: {e}", cause=e
            ) from e
