"""
Tests for src.database.models ORM definitions — Phase 10.
"""

import datetime
import json
import pytest

from src.database.database_manager import DatabaseManager
from src.database.models import (
    MeasurementSession,
    ObjectMeasurement,
    DetectionRecord,
    CalibrationRecord,
    ReportRecord,
)


@pytest.fixture
def db(tmp_path):
    """Provide a fresh, initialized DatabaseManager for each test."""
    _db = DatabaseManager(database_path=tmp_path / "test.db")
    _db.initialize()
    yield _db
    _db.shutdown()


def _make_session(sid: str) -> MeasurementSession:
    return MeasurementSession(
        session_id=sid,
        name="Test Session",
        source_type="image",
        detection_method="contour",
        created_at=datetime.datetime.utcnow(),
        total_objects=2,
        measured_count=2,
        failed_count=0,
        status="complete",
    )


class TestMeasurementSessionModel:

    def test_insert_and_retrieve(self, db):
        with db.session_scope() as sess:
            s = _make_session("sid_001")
            sess.add(s)

        with db.session_scope() as sess:
            found = sess.query(MeasurementSession).filter_by(session_id="sid_001").first()
            assert found is not None
            assert found.name == "Test Session"
            assert found.total_objects == 2

    def test_as_dict_keys(self, db):
        with db.session_scope() as sess:
            s = _make_session("sid_002")
            sess.add(s)

        with db.session_scope() as sess:
            found = sess.query(MeasurementSession).filter_by(session_id="sid_002").first()
            d = found.as_dict()
            for key in [
                "session_id", "name", "created_at", "source_type",
                "detection_method", "total_objects", "measured_count",
                "failed_count", "status",
            ]:
                assert key in d, f"Missing key: {key}"


class TestObjectMeasurementModel:

    def test_insert_with_session_fk(self, db):
        with db.session_scope() as sess:
            s = _make_session("sid_m01")
            sess.add(s)
            sess.flush()

            m = ObjectMeasurement(
                session_fk=s.id,
                object_id=0,
                detection_method="contour",
                width=5.0,
                height=3.0,
                area=15.0,
                perimeter=16.0,
                length_unit="cm",
                area_unit="cm2",
                center_x_px=100.0,
                center_y_px=80.0,
                measurement_method="scale",
                measurement_status="success",
                created_at=datetime.datetime.utcnow(),
            )
            m.set_validation_messages([])
            sess.add(m)

        with db.session_scope() as sess:
            found = sess.query(ObjectMeasurement).filter_by(object_id=0).first()
            assert found is not None
            assert found.width == pytest.approx(5.0)
            assert found.measurement_status == "success"

    def test_validation_messages_round_trip(self, db):
        with db.session_scope() as sess:
            s = _make_session("sid_m02")
            sess.add(s)
            sess.flush()

            m = ObjectMeasurement(
                session_fk=s.id,
                object_id=1,
                detection_method="yolo",
                measurement_status="partial",
                length_unit="mm",
                area_unit="mm2",
                center_x_px=0.0,
                center_y_px=0.0,
                measurement_method="scale",
                created_at=datetime.datetime.utcnow(),
            )
            m.set_validation_messages(["Width estimated", "Height estimated"])
            sess.add(m)

        with db.session_scope() as sess:
            found = sess.query(ObjectMeasurement).filter_by(
                object_id=1, session_fk=found.session_fk if False else found.session_fk
            ).first() if False else \
                sess.query(ObjectMeasurement).filter_by(object_id=1).first()
            msgs = found.get_validation_messages()
            assert len(msgs) == 2
            assert "Width estimated" in msgs

    def test_cascade_delete_with_session(self, db):
        with db.session_scope() as sess:
            s = _make_session("sid_m03")
            sess.add(s)
            sess.flush()
            m = ObjectMeasurement(
                session_fk=s.id, object_id=0, detection_method="contour",
                measurement_status="success", length_unit="cm", area_unit="cm2",
                center_x_px=0.0, center_y_px=0.0, measurement_method="scale",
                created_at=datetime.datetime.utcnow(),
            )
            m.set_validation_messages([])
            sess.add(m)

        with db.session_scope() as sess:
            s = sess.query(MeasurementSession).filter_by(session_id="sid_m03").first()
            sess.delete(s)

        with db.session_scope() as sess:
            remaining = sess.query(ObjectMeasurement).count()
            assert remaining == 0


class TestDetectionRecordModel:

    def test_insert_detection(self, db):
        with db.session_scope() as sess:
            s = _make_session("sid_d01")
            sess.add(s)
            sess.flush()
            d = DetectionRecord(
                session_fk=s.id,
                object_id=0,
                class_id=0,
                class_name="bottle",
                confidence=0.91,
                bbox_x=10, bbox_y=20, bbox_width=50, bbox_height=80,
                detection_method="yolo",
                created_at=datetime.datetime.utcnow(),
            )
            sess.add(d)

        with db.session_scope() as sess:
            found = sess.query(DetectionRecord).filter_by(class_name="bottle").first()
            assert found is not None
            assert found.confidence == pytest.approx(0.91)
            assert found.bbox_width == 50


class TestCalibrationRecordModel:

    def test_insert_calibration(self, db):
        with db.session_scope() as sess:
            cal = CalibrationRecord(
                profile_id="cal_test_001",
                name="Scale Cal",
                method="scale",
                unit="cm",
                pixels_per_unit=50.0,
                calibration_status="valid",
                created_at=datetime.datetime.utcnow(),
            )
            sess.add(cal)

        with db.session_scope() as sess:
            found = sess.query(CalibrationRecord).filter_by(profile_id="cal_test_001").first()
            assert found is not None
            assert found.pixels_per_unit == pytest.approx(50.0)
            assert found.unit == "cm"

    def test_unique_profile_id_constraint(self, db):
        from src.database.exceptions import DatabaseError
        with db.session_scope() as sess:
            cal = CalibrationRecord(
                profile_id="cal_dup_001", name="A", method="scale",
                unit="cm", calibration_status="valid",
                created_at=datetime.datetime.utcnow(),
            )
            sess.add(cal)

        with pytest.raises(DatabaseError):
            with db.session_scope() as sess:
                cal2 = CalibrationRecord(
                    profile_id="cal_dup_001", name="B", method="scale",
                    unit="mm", calibration_status="valid",
                    created_at=datetime.datetime.utcnow(),
                )
                sess.add(cal2)


class TestReportRecordModel:

    def test_insert_report(self, db):
        with db.session_scope() as sess:
            s = _make_session("sid_r01")
            sess.add(s)
            sess.flush()
            r = ReportRecord(
                session_fk=s.id,
                report_name="report_test.pdf",
                report_format="pdf",
                file_path="/tmp/report_test.pdf",
                status="generated",
                created_at=datetime.datetime.utcnow(),
            )
            sess.add(r)

        with db.session_scope() as sess:
            found = sess.query(ReportRecord).filter_by(report_name="report_test.pdf").first()
            assert found is not None
            assert found.report_format == "pdf"
