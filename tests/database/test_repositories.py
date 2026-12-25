"""
Tests for all four repository classes — Phase 10.
"""

import datetime
import pytest

from src.database.database_manager import DatabaseManager
from src.database.models import (
    MeasurementSession, ObjectMeasurement, DetectionRecord, CalibrationRecord,
)
from src.database.repositories.session_repository import SessionRepository
from src.database.repositories.measurement_repository import MeasurementRepository
from src.database.repositories.detection_repository import DetectionRepository
from src.database.repositories.calibration_repository import CalibrationRepository


@pytest.fixture
def db(tmp_path):
    _db = DatabaseManager(database_path=tmp_path / "test.db")
    _db.initialize()
    yield _db
    _db.shutdown()


def _session(sid: str, method: str = "contour") -> MeasurementSession:
    return MeasurementSession(
        session_id=sid,
        name=f"Session {sid}",
        source_type="image",
        detection_method=method,
        created_at=datetime.datetime.utcnow(),
        total_objects=1,
        measured_count=1,
        failed_count=0,
        status="complete",
    )


class TestSessionRepository:

    def test_create_and_get_by_id(self, db):
        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            rec = repo.create_session(
                session_id="sr_001",
                name="Repo Test",
                source_type="image",
                detection_method="yolo",
            )
            sid_pk = rec.id

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            found = repo.get_by_id("sr_001")
            assert found is not None
            assert found.name == "Repo Test"

    def test_get_by_id_not_found(self, db):
        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            assert repo.get_by_id("nonexistent") is None

    def test_list_all_pagination(self, db):
        with db.session_scope() as sess:
            for i in range(5):
                sess.add(_session(f"list_{i:03d}"))

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            page1, total = repo.list_all(page=1, page_size=3)
            assert total == 5
            assert len(page1) == 3

            page2, total2 = repo.list_all(page=2, page_size=3)
            assert total2 == 5
            assert len(page2) == 2

    def test_filter_by_name(self, db):
        with db.session_scope() as sess:
            sess.add(_session("fn_001"))
            sess.add(MeasurementSession(
                session_id="fn_002",
                name="Alpha Session",
                source_type="image",
                detection_method="contour",
                created_at=datetime.datetime.utcnow(),
                status="complete",
            ))
            sess.add(MeasurementSession(
                session_id="fn_003",
                name="Beta Session",
                source_type="image",
                detection_method="contour",
                created_at=datetime.datetime.utcnow(),
                status="complete",
            ))

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            results, count = repo.filter_sessions(name_query="Alpha")
            assert count == 1
            assert results[0].session_id == "fn_002"

    def test_filter_by_method(self, db):
        with db.session_scope() as sess:
            sess.add(_session("fm_001", method="yolo"))
            sess.add(_session("fm_002", method="contour"))
            sess.add(_session("fm_003", method="yolo"))

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            results, count = repo.filter_sessions(detection_method="yolo")
            assert count == 2

    def test_filter_by_date_range(self, db):
        old_dt = datetime.datetime(2025, 1, 1, 0, 0, 0)
        new_dt = datetime.datetime.utcnow()
        with db.session_scope() as sess:
            old = _session("date_001")
            old.created_at = old_dt
            new = _session("date_002")
            new.created_at = new_dt
            sess.add(old)
            sess.add(new)

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            results, count = repo.filter_sessions(
                date_from=datetime.datetime(2026, 1, 1)
            )
            assert count == 1
            assert results[0].session_id == "date_002"

    def test_delete_session(self, db):
        with db.session_scope() as sess:
            sess.add(_session("del_001"))

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            deleted = repo.delete_session("del_001")
            assert deleted is True

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            assert repo.get_by_id("del_001") is None

    def test_delete_nonexistent_returns_false(self, db):
        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            assert repo.delete_session("does_not_exist") is False

    def test_update_session(self, db):
        with db.session_scope() as sess:
            sess.add(_session("upd_001"))

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            updated = repo.update_session("upd_001", {"name": "Renamed", "notes": "Updated"})
            assert updated is True

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            rec = repo.get_by_id("upd_001")
            assert rec.name == "Renamed"
            assert rec.notes == "Updated"

    def test_get_total_count(self, db):
        with db.session_scope() as sess:
            for i in range(3):
                sess.add(_session(f"count_{i}"))

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            assert repo.get_total_count() == 3

    def test_get_method_distribution(self, db):
        with db.session_scope() as sess:
            sess.add(_session("dist_001", method="yolo"))
            sess.add(_session("dist_002", method="yolo"))
            sess.add(_session("dist_003", method="contour"))

        with db.session_scope() as sess:
            repo = SessionRepository(sess)
            dist = repo.get_method_distribution()
            assert dist.get("yolo") == 2
            assert dist.get("contour") == 1


class TestMeasurementRepository:

    def _insert_session_with_measurements(self, db, n: int = 3) -> int:
        """Insert a session with n measurements; return session primary key."""
        with db.session_scope() as sess:
            s = _session("mr_base")
            sess.add(s)
            sess.flush()
            pk = s.id
            for i in range(n):
                m = ObjectMeasurement(
                    session_fk=pk,
                    object_id=i,
                    detection_method="contour",
                    width=float(i + 1),
                    height=float(i + 1),
                    area=float((i + 1) ** 2),
                    perimeter=float(4 * (i + 1)),
                    length_unit="cm",
                    area_unit="cm2",
                    center_x_px=0.0,
                    center_y_px=0.0,
                    measurement_method="scale",
                    measurement_status="success",
                    created_at=datetime.datetime.utcnow(),
                )
                m.set_validation_messages([])
                sess.add(m)
        return pk

    def test_get_by_session_fk(self, db):
        pk = self._insert_session_with_measurements(db, n=3)
        with db.session_scope() as sess:
            repo = MeasurementRepository(sess)
            results = repo.get_by_session_fk(pk)
            assert len(results) == 3

    def test_get_successful_measurements(self, db):
        with db.session_scope() as sess:
            s = _session("mr_succ")
            sess.add(s)
            sess.flush()
            for i, status in enumerate(["success", "failed", "partial"]):
                m = ObjectMeasurement(
                    session_fk=s.id, object_id=i, detection_method="contour",
                    width=1.0, height=1.0, area=1.0,
                    length_unit="cm", area_unit="cm2",
                    center_x_px=0.0, center_y_px=0.0,
                    measurement_method="scale",
                    measurement_status=status,
                    created_at=datetime.datetime.utcnow(),
                )
                m.set_validation_messages([])
                sess.add(m)

        with db.session_scope() as sess:
            s = sess.query(MeasurementSession).filter_by(session_id="mr_succ").first()
            repo = MeasurementRepository(sess)
            successful = repo.get_successful_measurements(s.id)
            assert len(successful) == 2
            statuses = {m.measurement_status for m in successful}
            assert "failed" not in statuses

    def test_compute_statistics(self, db):
        pk = self._insert_session_with_measurements(db, n=3)
        with db.session_scope() as sess:
            repo = MeasurementRepository(sess)
            stats = repo.compute_statistics(length_unit="cm")
            assert "avg_width" in stats
            assert stats["avg_width"] is not None
            assert stats["min_area"] is not None
            assert stats["max_area"] is not None
            assert stats["min_area"] <= stats["max_area"]

    def test_compute_statistics_empty_db(self, db):
        with db.session_scope() as sess:
            repo = MeasurementRepository(sess)
            stats = repo.compute_statistics(length_unit="cm")
            # Should return empty dict or dict with None values — not raise
            assert isinstance(stats, dict)


class TestDetectionRepository:

    def test_get_by_session_fk(self, db):
        with db.session_scope() as sess:
            s = _session("dr_001")
            sess.add(s)
            sess.flush()
            for i in range(2):
                d = DetectionRecord(
                    session_fk=s.id, object_id=i,
                    class_id=i, class_name=f"cls_{i}",
                    confidence=0.9, bbox_x=0, bbox_y=0,
                    bbox_width=50, bbox_height=60,
                    detection_method="yolo",
                    created_at=datetime.datetime.utcnow(),
                )
                sess.add(d)

        with db.session_scope() as sess:
            s = sess.query(MeasurementSession).filter_by(session_id="dr_001").first()
            repo = DetectionRepository(sess)
            results = repo.get_by_session_fk(s.id)
            assert len(results) == 2

    def test_get_class_distribution(self, db):
        with db.session_scope() as sess:
            s = _session("dr_dist")
            sess.add(s)
            sess.flush()
            for cls, count in [("cat", 3), ("dog", 2)]:
                for _ in range(count):
                    d = DetectionRecord(
                        session_fk=s.id, object_id=0,
                        class_name=cls, confidence=0.8,
                        bbox_x=0, bbox_y=0,
                        bbox_width=10, bbox_height=10,
                        detection_method="yolo",
                        created_at=datetime.datetime.utcnow(),
                    )
                    sess.add(d)

        with db.session_scope() as sess:
            repo = DetectionRepository(sess)
            dist = repo.get_class_distribution()
            assert dist.get("cat") == 3
            assert dist.get("dog") == 2


class TestCalibrationRepository:

    def _make_mock_profile(self):
        """Return a minimal mock object matching CalibrationProfile interface."""
        from unittest.mock import MagicMock
        profile = MagicMock()
        profile.profile_id = "cal_repo_001"
        profile.name = "Mock Scale Cal"
        profile.method.value = "scale"
        profile.unit = "cm"
        profile.pixels_per_unit = 48.0
        profile.homography = None
        profile.source_image_size = (640, 480)
        profile.plane_size = None
        profile.reference_length = 10.0
        profile.reference_pixel_length = 480.0
        profile.status.value = "valid"
        return profile

    def test_get_or_create_creates_new(self, db):
        profile = self._make_mock_profile()
        with db.session_scope() as sess:
            repo = CalibrationRepository(sess)
            rec = repo.get_or_create_from_profile(profile)
            assert rec.profile_id == "cal_repo_001"
            assert rec.pixels_per_unit == pytest.approx(48.0)

    def test_get_or_create_returns_existing(self, db):
        profile = self._make_mock_profile()
        # First call creates
        with db.session_scope() as sess:
            repo = CalibrationRepository(sess)
            rec1 = repo.get_or_create_from_profile(profile)
            pk1 = rec1.id

        # Second call returns same record
        with db.session_scope() as sess:
            repo = CalibrationRepository(sess)
            rec2 = repo.get_or_create_from_profile(profile)
            assert rec2.id == pk1
