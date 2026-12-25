"""
database.repositories.measurement_repository
--------------------------------------------
CRUD and query operations for ObjectMeasurement records.
"""

import logging
from typing import List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from src.database.exceptions import DatabaseQueryError, DatabaseIntegrityError
from src.database.models import ObjectMeasurement

logger = logging.getLogger(__name__)


class MeasurementRepository:
    """
    Data-access layer for ObjectMeasurement records.
    
    Parameters
    ----------
    db_session : Session
        Active SQLAlchemy session.
    """

    def __init__(self, db_session: Session):
        self.db_session = db_session

    def get_by_id(self, measurement_id: int) -> Optional[ObjectMeasurement]:
        """Retrieve a measurement by its primary key."""
        try:
            return (
                self.db_session
                .query(ObjectMeasurement)
                .filter_by(id=measurement_id)
                .first()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve measurement {measurement_id}: {e}", cause=e
            ) from e

    def get_by_session_fk(self, session_fk: int) -> List[ObjectMeasurement]:
        """Return all measurements belonging to a session."""
        try:
            return (
                self.db_session
                .query(ObjectMeasurement)
                .filter_by(session_fk=session_fk)
                .order_by(ObjectMeasurement.object_id)
                .all()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve measurements for session fk={session_fk}: {e}",
                cause=e,
            ) from e

    def get_successful_measurements(
        self, session_fk: int
    ) -> List[ObjectMeasurement]:
        """Return only successful measurements from a session."""
        try:
            return (
                self.db_session
                .query(ObjectMeasurement)
                .filter_by(session_fk=session_fk)
                .filter(
                    ObjectMeasurement.measurement_status.in_(["success", "partial"])
                )
                .all()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve successful measurements: {e}", cause=e
            ) from e

    def get_total_count(self) -> int:
        """Return total number of measurements across all sessions."""
        return self.db_session.query(func.count(ObjectMeasurement.id)).scalar() or 0

    def get_successful_count(self) -> int:
        """Return total number of successful measurements."""
        try:
            return (
                self.db_session
                .query(func.count(ObjectMeasurement.id))
                .filter(
                    ObjectMeasurement.measurement_status.in_(["success", "partial"])
                )
                .scalar() or 0
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot count successful measurements: {e}", cause=e
            ) from e

    def compute_statistics(self, length_unit: str = "cm") -> dict:
        """
        Compute aggregate statistics for measurements with the given unit.
        
        Returns
        -------
        dict
            Keys: avg_width, avg_height, avg_area, min_area, max_area
        """
        try:
            # Only use successful measurements with matching units
            query = (
                self.db_session
                .query(
                    func.avg(ObjectMeasurement.width).label("avg_width"),
                    func.avg(ObjectMeasurement.height).label("avg_height"),
                    func.avg(ObjectMeasurement.area).label("avg_area"),
                    func.min(ObjectMeasurement.area).label("min_area"),
                    func.max(ObjectMeasurement.area).label("max_area"),
                )
                .filter(
                    ObjectMeasurement.measurement_status.in_(["success", "partial"]),
                    ObjectMeasurement.length_unit == length_unit,
                    ObjectMeasurement.width.isnot(None),
                    ObjectMeasurement.height.isnot(None),
                    ObjectMeasurement.area.isnot(None),
                )
            )

            result = query.first()
            if result is None:
                return {}

            return {
                "avg_width": float(result.avg_width) if result.avg_width else None,
                "avg_height": float(result.avg_height) if result.avg_height else None,
                "avg_area": float(result.avg_area) if result.avg_area else None,
                "min_area": float(result.min_area) if result.min_area else None,
                "max_area": float(result.max_area) if result.max_area else None,
            }

        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot compute statistics: {e}", cause=e
            ) from e
