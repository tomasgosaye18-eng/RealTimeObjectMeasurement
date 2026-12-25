"""
Tests for src.history.history_service — Phase 10.
"""

import datetime
import pytest

from src.database.database_manager import DatabaseManager
from src.database.models import MeasurementSession
from src.history.history_service import HistoryService
from src.history.history_filter import HistoryFilter


@pytest.fixture
def db(tmp_path):
    _db = DatabaseManager(database_path=tmp_path / "test.db")
    _db.initialize()
    yield _db
    _db.shutdown()


def _insert_sessions(db, specs: list) -> None:
    """Insert sessions from a list of (session_id, name, method, dt) tuples."""
    with db.session_scope() as sess:
        for sid, name, method, dt in specs:
            s = MeasurementSession(
                session_id=sid, name=name,
                source_type="image",
                detection_method=method,
                created_at=dt,
                total_objects=1, measured_count=1, failed_count=0,
                status="complete",
            )
            sess.add(s)


class TestHistoryServiceRetrieval:

    def test_get_recent_sessions_empty_db(self, db):
        service = HistoryService(db)
        sessions, total = service.get_recent_sessions(page=1, page_size=20)
        assert sessions == []
        assert total == 0

    def test_get_recent_sessions_returns_all(self, db):
        _insert_sessions(db, [
            ("s1", "Alpha", "yolo",    datetime.datetime.utcnow()),
            ("s2", "Beta",  "contour", datetime.datetime.utcnow()),
            ("s3", "Gamma", "yolo",    datetime.datetime.utcnow()),
        ])
        service = HistoryService(db)
        sessions, total = service.get_recent_sessions(page=1, page_size=20)
        assert total == 3
        assert len(sessions) == 3

    def test_get_total_count(self, db):
        _insert_sessions(db, [
            ("tc1", "A", "yolo",    datetime.datetime.utcnow()),
            ("tc2", "B", "contour", datetime.datetime.utcnow()),
        ])
        service = HistoryService(db)
        assert service.get_total_count() == 2


class TestHistoryServiceSearch:

    def test_search_by_name_found(self, db):
        _insert_sessions(db, [
            ("srch1", "Object Scan April",  "yolo",    datetime.datetime.utcnow()),
            ("srch2", "Lab Calibration Run", "contour", datetime.datetime.utcnow()),
        ])
        service = HistoryService(db)
        results, total = service.search_by_name("April")
        assert total == 1
        assert results[0].session_id == "srch1"

    def test_search_by_name_case_insensitive(self, db):
        _insert_sessions(db, [
            ("ci1", "YOLO Detection Test", "yolo", datetime.datetime.utcnow()),
        ])
        service = HistoryService(db)
        results, total = service.search_by_name("yolo detection")
        assert total == 1

    def test_search_by_name_not_found(self, db):
        _insert_sessions(db, [("nf1", "Alpha", "yolo", datetime.datetime.utcnow())])
        service = HistoryService(db)
        results, total = service.search_by_name("zzzzz")
        assert total == 0
        assert results == []

    def test_search_by_name_empty_query(self, db):
        service = HistoryService(db)
        results, total = service.search_by_name("")
        assert results == []

    def test_search_by_session_id(self, db):
        _insert_sessions(db, [("sid_find", "Find Me", "contour", datetime.datetime.utcnow())])
        service = HistoryService(db)
        found = service.search_by_session_id("sid_find")
        assert found is not None
        assert found.name == "Find Me"

    def test_search_by_session_id_not_found(self, db):
        service = HistoryService(db)
        assert service.search_by_session_id("does_not_exist") is None


class TestHistoryServiceFilter:

    def test_filter_by_method(self, db):
        _insert_sessions(db, [
            ("f1", "A", "yolo",    datetime.datetime.utcnow()),
            ("f2", "B", "contour", datetime.datetime.utcnow()),
            ("f3", "C", "yolo",    datetime.datetime.utcnow()),
        ])
        service = HistoryService(db)
        results, total = service.filter_sessions(detection_method="yolo")
        assert total == 2
        for s in results:
            assert s.detection_method == "yolo"

    def test_filter_by_date_range(self, db):
        old = datetime.datetime(2024, 6, 1)
        new = datetime.datetime.utcnow()
        _insert_sessions(db, [
            ("dr1", "Old Session", "contour", old),
            ("dr2", "New Session", "contour", new),
        ])
        service = HistoryService(db)
        results, total = service.filter_sessions(
            date_from=datetime.datetime(2026, 1, 1)
        )
        assert total == 1
        assert results[0].session_id == "dr2"

    def test_filter_by_status(self, db):
        with db.session_scope() as sess:
            for sid, status in [("st1", "complete"), ("st2", "error"), ("st3", "complete")]:
                sess.add(MeasurementSession(
                    session_id=sid, name=sid, source_type="image",
                    detection_method="contour",
                    created_at=datetime.datetime.utcnow(),
                    status=status,
                ))
        service = HistoryService(db)
        results, total = service.filter_sessions(status="complete")
        assert total == 2

    def test_filter_has_calibration(self, db):
        with db.session_scope() as sess:
            # Insert calibration record first
            from src.database.models import CalibrationRecord
            cal = CalibrationRecord(
                profile_id="cal_flt_001", name="Test Cal",
                method="scale", unit="cm",
                calibration_status="valid",
                created_at=datetime.datetime.utcnow(),
            )
            sess.add(cal)
            sess.flush()

            sess.add(MeasurementSession(
                session_id="hcal1", name="With Cal", source_type="image",
                detection_method="contour",
                created_at=datetime.datetime.utcnow(),
                status="complete", calibration_id=cal.id,
            ))
            sess.add(MeasurementSession(
                session_id="hcal2", name="No Cal", source_type="image",
                detection_method="contour",
                created_at=datetime.datetime.utcnow(),
                status="complete",
            ))

        service = HistoryService(db)
        with_cal, total_w = service.filter_sessions(has_calibration=True)
        without_cal, total_wo = service.filter_sessions(has_calibration=False)
        assert total_w == 1
        assert with_cal[0].session_id == "hcal1"
        assert total_wo == 1
        assert without_cal[0].session_id == "hcal2"

    def test_apply_filter_object(self, db):
        _insert_sessions(db, [
            ("af1", "Alpha", "yolo",    datetime.datetime.utcnow()),
            ("af2", "Beta",  "contour", datetime.datetime.utcnow()),
        ])
        service = HistoryService(db)
        f = HistoryFilter(detection_method="yolo")
        results, total = service.apply_filter(f)
        assert total == 1
        assert results[0].session_id == "af1"

    def test_pagination_page_size(self, db):
        _insert_sessions(db, [
            (f"pg_{i:02d}", f"Session {i}", "contour", datetime.datetime.utcnow())
            for i in range(10)
        ])
        service = HistoryService(db)
        page1, total = service.filter_sessions(page=1, page_size=4)
        page2, _     = service.filter_sessions(page=2, page_size=4)
        page3, _     = service.filter_sessions(page=3, page_size=4)
        assert total == 10
        assert len(page1) == 4
        assert len(page2) == 4
        assert len(page3) == 2


class TestHistoryServiceDeletion:

    def test_delete_session(self, db):
        _insert_sessions(db, [("del_01", "Delete Me", "contour", datetime.datetime.utcnow())])
        service = HistoryService(db)
        success, msg = service.delete_session("del_01")
        assert success is True
        assert service.session_exists("del_01") is False

    def test_delete_nonexistent(self, db):
        service = HistoryService(db)
        success, msg = service.delete_session("not_here")
        assert success is False

    def test_delete_multiple(self, db):
        _insert_sessions(db, [
            ("dm1", "A", "yolo",    datetime.datetime.utcnow()),
            ("dm2", "B", "contour", datetime.datetime.utcnow()),
            ("dm3", "C", "yolo",    datetime.datetime.utcnow()),
        ])
        service = HistoryService(db)
        deleted, failed, errors = service.delete_multiple(["dm1", "dm2", "missing"])
        assert deleted == 2
        assert failed == 1
        assert service.get_total_count() == 1

    def test_session_exists(self, db):
        _insert_sessions(db, [("ex1", "Exists", "yolo", datetime.datetime.utcnow())])
        service = HistoryService(db)
        assert service.session_exists("ex1") is True
        assert service.session_exists("not_ex") is False


class TestHistoryServiceDetail:

    def test_get_session_detail_structure(self, db):
        from src.database.session_manager import SessionManager
        from src.measurement.measurement_result import (
            MeasurementResult, ObjectMeasurement as ObjM, MeasurementStatus,
        )
        m = ObjM(
            object_id=0, width=5.0, height=3.0, area=15.0, perimeter=16.0,
            length_unit="cm", area_unit="cm2", center_x_px=0.0, center_y_px=0.0,
            measurement_method="scale", status=MeasurementStatus.SUCCESS,
        )
        result = MeasurementResult(
            measurements=[m], total_objects=1, successful_count=1, failed_count=0,
        )
        manager = SessionManager(db)
        sid = manager.save_session(
            name="Detail Test", source_type="image",
            detection_method="contour", measurement_result=result,
        )
        service = HistoryService(db)
        detail = service.get_session_detail(sid)

        assert detail is not None
        assert "session" in detail
        assert "measurements" in detail
        assert "detections" in detail
        assert "calibration" in detail
        assert "summary" in detail
        assert len(detail["measurements"]) == 1

    def test_get_session_detail_not_found(self, db):
        service = HistoryService(db)
        assert service.get_session_detail("no_such_session") is None
