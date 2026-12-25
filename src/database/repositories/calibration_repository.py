"""
database.repositories.calibration_repository
--------------------------------------------
CRUD and query operations for CalibrationRecord records.
"""

import json
import logging
from typing import Optional

from sqlalchemy.orm import Session

from src.database.exceptions import DatabaseQueryError, DatabaseIntegrityError
from src.database.models import CalibrationRecord

logger = logging.getLogger(__name__)


class CalibrationRepository:
    """
    Data-access layer for CalibrationRecord records.
    
    Parameters
    ----------
    db_session : Session
        Active SQLAlchemy session.
    """

    def __init__(self, db_session: Session):
        self.db_session = db_session

    def get_by_profile_id(self, profile_id: str) -> Optional[CalibrationRecord]:
        """Retrieve a calibration record by its profile_id."""
        try:
            return (
                self.db_session
                .query(CalibrationRecord)
                .filter_by(profile_id=profile_id)
                .first()
            )
        except Exception as e:
            raise DatabaseQueryError(
                f"Cannot retrieve calibration {profile_id}: {e}", cause=e
            ) from e

    def get_or_create_from_profile(self, calibration_profile) -> CalibrationRecord:
        """
        Get an existing CalibrationRecord or create one from a CalibrationProfile.
        
        Parameters
        ----------
        calibration_profile : CalibrationProfile
            Phase 6 calibration profile instance.
        
        Returns
        -------
        CalibrationRecord
            Existing or newly created record.
        """
        try:
            # Check if already exists
            existing = self.get_by_profile_id(calibration_profile.profile_id)
            if existing is not None:
                return existing

            # Create new record
            homography_json = None
            if calibration_profile.homography is not None:
                try:
                    import numpy as np
                    homography_json = json.dumps(
                        calibration_profile.homography.tolist()
                    )
                except Exception as e:
                    logger.warning("Failed to serialise homography: %s", e)

            metadata = {
                "source_image_size": calibration_profile.source_image_size,
                "plane_size": calibration_profile.plane_size,
                "reference_length": calibration_profile.reference_length,
                "reference_pixel_length": calibration_profile.reference_pixel_length,
            }
            metadata_json = json.dumps(metadata)

            record = CalibrationRecord(
                profile_id=calibration_profile.profile_id,
                name=calibration_profile.name,
                method=str(calibration_profile.method.value),
                unit=calibration_profile.unit,
                pixels_per_unit=calibration_profile.pixels_per_unit,
                homography_json=homography_json,
                metadata_json=metadata_json,
                calibration_status=str(calibration_profile.status.value),
            )

            self.db_session.add(record)
            self.db_session.flush()
            logger.debug(
                "Created calibration record: %s", calibration_profile.profile_id
            )
            return record

        except Exception as e:
            raise DatabaseIntegrityError(
                f"Cannot create calibration record: {e}", cause=e
            ) from e
