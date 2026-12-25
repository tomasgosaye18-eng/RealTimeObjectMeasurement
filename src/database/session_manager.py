"""
database.session_manager
------------------------
High-level session management for saving complete measurement sessions.

SessionManager coordinates writing:
- One MeasurementSession record
- Multiple ObjectMeasurement records
- Multiple DetectionRecord records
- One optional CalibrationRecord (if calibrated)

This module prevents the GUI from needing to understand database
internals or transaction semantics.

Usage
-----
    from src.database import DatabaseManager, SessionManager

    db = DatabaseManager()
    db.initialize()

    manager = SessionManager(db)

    # Save a complete session
    session_id = manager.save_session(
        name="My Measurement Session",
        source_type="image",
        source_path="path/to/image.jpg",
        detection_method="yolo",
        measurement_result=measurement_result,
        yolo_result=yolo_result,
        calibration_profile=profile,
    )
"""

import logging
import uuid
from datetime import datetime
from typing import List, Optional

from src.database.database_manager import DatabaseManager
from src.database.exceptions import DatabaseError
from src.database.models import (
    CalibrationRecord,
    DetectionRecord,
    MeasurementSession,
    ObjectMeasurement,
)
from src.database.repositories.calibration_repository import CalibrationRepository
from src.database.repositories.session_repository import SessionRepository
from src.measurement.measurement_result import MeasurementResult
from src.yolo.yolo_result import YOLOResult

logger = logging.getLogger(__name__)


class SessionManager:
    """
    High-level interface for saving complete measurement sessions.
    
    Parameters
    ----------
    db_manager : DatabaseManager
        Initialized database manager instance.
    """

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def save_session(
        self,
        name: str,
        source_type: str,
        detection_method: str,
        measurement_result: MeasurementResult,
        source_path: Optional[str] = None,
        yolo_result: Optional[YOLOResult] = None,
        calibration_profile=None,
        notes: Optional[str] = None,
    ) -> str:
        """
        Save a complete measurement session with all related records.
        
        Parameters
        ----------
        name : str
            Session name.
        source_type : str
            'image' | 'video' | 'webcam'
        detection_method : str
            'contour' | 'yolo' | 'unknown'
        measurement_result : MeasurementResult
            Phase 7 measurement result containing ObjectMeasurement instances.
        source_path : str, optional
            File path for image/video sources.
        yolo_result : YOLOResult, optional
            Phase 8 YOLO detection result (required if detection_method='yolo').
        calibration_profile : CalibrationProfile, optional
            Phase 6 calibration profile used for measurements.
        notes : str, optional
            Freeform notes.
        
        Returns
        -------
        str
            The session_id of the created session.
        
        Raises
        ------
        DatabaseError
            If the save operation fails.
        """
        try:
            with self.db_manager.session_scope() as db_session:
                # 1. Handle calibration
                calibration_id = None
                if calibration_profile is not None:
                    cal_repo = CalibrationRepository(db_session)
                    cal_record = cal_repo.get_or_create_from_profile(
                        calibration_profile
                    )
                    calibration_id = cal_record.id

                # 2. Create MeasurementSession
                session_id = self._generate_session_id()
                session_record = MeasurementSession(
                    session_id=session_id,
                    name=name,
                    created_at=datetime.utcnow(),
                    source_type=source_type,
                    source_path=source_path,
                    detection_method=detection_method,
                    calibration_id=calibration_id,
                    total_objects=measurement_result.total_objects,
                    measured_count=measurement_result.successful_count,
                    failed_count=measurement_result.failed_count,
                    processing_time_ms=measurement_result.processing_time_ms,
                    status="complete",
                    notes=notes,
                )
                db_session.add(session_record)
                db_session.flush()  # Get the auto-incremented id

                # 3. Create ObjectMeasurement records
                for obj_measurement in measurement_result.measurements:
                    measurement_record = ObjectMeasurement(
                        session_fk=session_record.id,
                        object_id=obj_measurement.object_id,
                        class_name=None,  # Filled from YOLO if available
                        detection_method=detection_method,
                        width=obj_measurement.width,
                        height=obj_measurement.height,
                        area=obj_measurement.area,
                        perimeter=obj_measurement.perimeter,
                        length_unit=obj_measurement.length_unit,
                        area_unit=obj_measurement.area_unit,
                        center_x_px=obj_measurement.center_x_px,
                        center_y_px=obj_measurement.center_y_px,
                        center_x_plane=obj_measurement.center_x_plane,
                        center_y_plane=obj_measurement.center_y_plane,
                        measurement_method=obj_measurement.measurement_method,
                        measurement_status=obj_measurement.status.value,
                        detection_confidence=None,  # Filled from YOLO
                        created_at=datetime.utcnow(),
                    )
                    measurement_record.set_validation_messages(
                        obj_measurement.validation_messages
                    )
                    db_session.add(measurement_record)

                # 4. Create DetectionRecord records (if YOLO)
                db_session.flush()   # make object_measurements visible to the query below

                if yolo_result is not None and yolo_result.has_detections():
                    for detection in yolo_result.detections:
                        detection_record = DetectionRecord(
                            session_fk=session_record.id,
                            object_id=detection.object_id,
                            class_id=detection.class_id,
                            class_name=detection.class_name,
                            confidence=detection.confidence,
                            bbox_x=detection.x,
                            bbox_y=detection.y,
                            bbox_width=detection.width,
                            bbox_height=detection.height,
                            detection_method=detection_method,
                            processing_time_ms=yolo_result.inference_time_ms,
                            created_at=datetime.utcnow(),
                        )
                        db_session.add(detection_record)

                        # Update corresponding measurement with class_name and confidence
                        for m_rec in db_session.query(ObjectMeasurement).filter_by(
                            session_fk=session_record.id,
                            object_id=detection.object_id,
                        ).all():
                            m_rec.class_name = detection.class_name
                            m_rec.detection_confidence = detection.confidence

                # Commit happens automatically in session_scope()

                logger.info(
                    "Saved measurement session: %s (ID: %s, objects: %d)",
                    name,
                    session_id,
                    measurement_result.total_objects,
                )

                return session_id

        except Exception as e:
            logger.error("Failed to save session: %s", e)
            raise DatabaseError(f"Failed to save session: {e}", cause=e) from e

    def _generate_session_id(self) -> str:
        """Generate a unique session identifier."""
        # Use UUID4 for uniqueness
        return f"session_{uuid.uuid4().hex[:16]}"
