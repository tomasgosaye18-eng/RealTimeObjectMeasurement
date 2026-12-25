"""
Tests for src.database.session_manager — Phase 10.
Verifies full session save with Phase 7 and Phase 8 data structures.
"""

import datetime
import pytest

from src.database.database_manager import DatabaseManager
from src.database.session_manager import SessionManager
from src.database.models import (
    MeasurementSession, ObjectMeasurement, DetectionRecord,
)
from src.measurement.measurement_result import (
    MeasurementResult, ObjectMeasurement as ObjM, MeasurementStatus,
)
from src.yolo.yolo_result import YOLOResult, YOLODetection


@pytest.fixture
def db(tmp_path):
    _db = DatabaseManager(database_path=tmp_path / "test.db")
    _db.initialize()
    yield _db
    _db.shutdown()


def _make_measurement_result(n: int = 2) -> MeasurementResult:
    """Return a MeasurementResult with n successful ObjectMeasurements."""
    measurements = []
    for i in range(n):
        measurements.append(ObjM(
            object_id=i,
            width=float(5 + i),
            height=float(3 + i),
            area=float((5 + i) * (3 + i)),
            perimeter=float(2 * (5 + i) + 2 * (3 + i)),
            length_unit="cm",
            area_unit="cm2",
            center_x_px=100.0 * i,
            center_y_px=80.0 * i,
            measurement_method="scale",
            status=MeasurementStatus.SUCCESS,
            validation_messages=[],
        ))
    return MeasurementResult(
        measurements=measurements,
        total_objects=n,
        successful_count=n,
        failed_count=0,
        processing_time_ms=15.0,
    )


def _make_yolo_result(n: int = 2) -> YOLOResult:
    detections = [
        YOLODetection(
            object_id=i,
            class_id=i,
            class_name=f"class_{i}",
            confidence=0.9 - i * 0.05,
            x=10 * i, y=10 * i,
            width=50, height=60,
        )
        for i in range(n)
    ]
    return YOLOResult(
        detections=detections,
        detection_count=n,
        model_name="yolov8n",
        inference_device="cpu",
        inference_time_ms=25.0,
        success=True,
    )


class TestSessionManagerSave:

    def test_save_basic_session(self, db):
        manager = SessionManager(db)
        result = _make_measurement_result(2)
        sid = manager.save_session(
            name="Basic Test",
            source_type="image",
            detection_method="contour",
            measurement_result=result,
        )
        assert sid is not None
        assert sid.startswith("session_")

    def test_save_persists_session_record(self, db):
        manager = SessionManager(db)
        result = _make_measurement_result(3)
        sid = manager.save_session(
            name="Persist Test",
            source_type="image",
            detection_method="contour",
            measurement_result=result,
        )
        with db.session_scope() as sess:
            rec = sess.query(MeasurementSession).filter_by(session_id=sid).first()
            assert rec is not None
            assert rec.name == "Persist Test"
            assert rec.total_objects == 3
            assert rec.measured_count == 3
            assert rec.failed_count == 0
            assert rec.status == "complete"

    def test_save_persists_object_measurements(self, db):
        manager = SessionManager(db)
        result = _make_measurement_result(2)
        sid = manager.save_session(
            name="Meas Test",
            source_type="image",
            detection_method="contour",
            measurement_result=result,
        )
        with db.session_scope() as sess:
            session = sess.query(MeasurementSession).filter_by(session_id=sid).first()
            measurements = sess.query(ObjectMeasurement).filter_by(
                session_fk=session.id
            ).all()
            assert len(measurements) == 2
            widths = {m.width for m in measurements}
            assert 5.0 in widths
            assert 6.0 in widths

    def test_save_with_yolo_result_persists_detections(self, db):
        manager = SessionManager(db)
        result = _make_measurement_result(2)
        yolo = _make_yolo_result(2)
        sid = manager.save_session(
            name="YOLO Test",
            source_type="image",
            detection_method="yolo",
            measurement_result=result,
            yolo_result=yolo,
        )
        with db.session_scope() as sess:
            session = sess.query(MeasurementSession).filter_by(session_id=sid).first()
            detections = sess.query(DetectionRecord).filter_by(
                session_fk=session.id
            ).all()
            assert len(detections) == 2
            class_names = {d.class_name for d in detections}
            assert "class_0" in class_names
            assert "class_1" in class_names

    def test_yolo_confidence_propagated_to_measurements(self, db):
        manager = SessionManager(db)
        result = _make_measurement_result(1)
        yolo = _make_yolo_result(1)
        sid = manager.save_session(
            name="Conf Propagation Test",
            source_type="image",
            detection_method="yolo",
            measurement_result=result,
            yolo_result=yolo,
        )
        with db.session_scope() as sess:
            session = sess.query(MeasurementSession).filter_by(session_id=sid).first()
            m = sess.query(ObjectMeasurement).filter_by(
                session_fk=session.id, object_id=0
            ).first()
            assert m is not None
            assert m.detection_confidence == pytest.approx(0.9)
            assert m.class_name == "class_0"

    def test_save_with_notes(self, db):
        manager = SessionManager(db)
        result = _make_measurement_result(1)
        sid = manager.save_session(
            name="Notes Test",
            source_type="webcam",
            detection_method="contour",
            measurement_result=result,
            notes="Lab session April 2026",
        )
        with db.session_scope() as sess:
            rec = sess.query(MeasurementSession).filter_by(session_id=sid).first()
            assert rec.notes == "Lab session April 2026"
            assert rec.source_type == "webcam"

    def test_session_count_increments(self, db):
        manager = SessionManager(db)
        assert db.get_session_count() == 0
        result = _make_measurement_result(1)
        manager.save_session(
            name="Count Test 1", source_type="image",
            detection_method="contour", measurement_result=result,
        )
        assert db.get_session_count() == 1
        manager.save_session(
            name="Count Test 2", source_type="image",
            detection_method="contour", measurement_result=result,
        )
        assert db.get_session_count() == 2

    def test_failed_measurements_saved_correctly(self, db):
        from src.measurement.measurement_result import ObjectMeasurement as ObjM
        failed = ObjM(
            object_id=0,
            status=MeasurementStatus.FAILED,
            validation_messages=["No calibration available."],
            length_unit="cm",
            area_unit="cm2",
            center_x_px=0.0,
            center_y_px=0.0,
            measurement_method="unknown",
        )
        result = MeasurementResult(
            measurements=[failed],
            total_objects=1,
            successful_count=0,
            failed_count=1,
        )
        manager = SessionManager(db)
        sid = manager.save_session(
            name="Failed Test", source_type="image",
            detection_method="contour", measurement_result=result,
        )
        with db.session_scope() as sess:
            rec = sess.query(MeasurementSession).filter_by(session_id=sid).first()
            assert rec.failed_count == 1
            assert rec.measured_count == 0
            m_rec = sess.query(ObjectMeasurement).filter_by(
                session_fk=rec.id
            ).first()
            assert m_rec.measurement_status == "failed"
            assert "No calibration available." in m_rec.get_validation_messages()
