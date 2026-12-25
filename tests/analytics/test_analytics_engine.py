"""
Tests for src.analytics.analytics_engine and statistics_calculator — Phase 10.
"""

import datetime
import pytest

from src.database.database_manager import DatabaseManager
from src.database.models import (
    MeasurementSession, ObjectMeasurement, DetectionRecord,
)
from src.analytics.analytics_engine import AnalyticsEngine
from src.analytics.statistics_calculator import StatisticsCalculator


@pytest.fixture
def db(tmp_path):
    _db = DatabaseManager(database_path=tmp_path / "test.db")
    _db.initialize()
    yield _db
    _db.shutdown()


def _insert_session(db, sid: str, method: str = "contour") -> int:
    with db.session_scope() as sess:
        s = MeasurementSession(
            session_id=sid, name=f"Session {sid}",
            source_type="image", detection_method=method,
            created_at=datetime.datetime.utcnow(),
            total_objects=0, measured_count=0, failed_count=0, status="complete",
        )
        sess.add(s)
        sess.flush()
        return s.id


def _insert_measurement(
    db, session_pk: int, obj_id: int,
    width: float, height: float, area: float,
    unit: str = "cm", area_unit: str = "cm2",
    status: str = "success",
) -> None:
    with db.session_scope() as sess:
        m = ObjectMeasurement(
            session_fk=session_pk, object_id=obj_id,
            detection_method="contour",
            width=width, height=height, area=area,
            perimeter=2 * (width + height),
            length_unit=unit, area_unit=area_unit,
            center_x_px=0.0, center_y_px=0.0,
            measurement_method="scale",
            measurement_status=status,
            created_at=datetime.datetime.utcnow(),
        )
        m.set_validation_messages([])
        sess.add(m)


class TestAnalyticsEngineEmptyDB:

    def test_full_summary_empty_db(self, db):
        engine = AnalyticsEngine(db)
        summary = engine.get_full_summary()
        assert summary.total_sessions == 0
        assert summary.total_objects == 0
        assert summary.successful_measurements == 0
        assert summary.failed_measurements == 0
        assert summary.has_data is False

    def test_method_distribution_empty_db(self, db):
        engine = AnalyticsEngine(db)
        dist = engine.get_method_distribution()
        assert dist.total_sessions == 0
        assert dist.method_counts == {}

    def test_class_distribution_empty_db(self, db):
        engine = AnalyticsEngine(db)
        assert engine.get_class_distribution() == {}

    def test_dimension_stats_empty_db(self, db):
        engine = AnalyticsEngine(db)
        stats = engine.get_dimension_stats_by_unit()
        assert stats == {}


class TestAnalyticsEngineWithData:

    def test_total_session_count(self, db):
        _insert_session(db, "a1", "yolo")
        _insert_session(db, "a2", "contour")
        engine = AnalyticsEngine(db)
        summary = engine.get_full_summary()
        assert summary.total_sessions == 2

    def test_successful_measurement_count(self, db):
        pk = _insert_session(db, "b1")
        _insert_measurement(db, pk, 0, 5.0, 3.0, 15.0, status="success")
        _insert_measurement(db, pk, 1, 4.0, 2.0, 8.0,  status="failed")
        _insert_measurement(db, pk, 2, 6.0, 4.0, 24.0, status="partial")
        engine = AnalyticsEngine(db)
        summary = engine.get_full_summary()
        assert summary.successful_measurements == 2    # success + partial
        assert summary.failed_measurements == 1

    def test_success_rate_calculation(self, db):
        pk = _insert_session(db, "c1")
        for i in range(8):
            _insert_measurement(db, pk, i, 5.0, 3.0, 15.0, status="success")
        for i in range(8, 10):
            _insert_measurement(db, pk, i, 0.0, 0.0, 0.0, status="failed")
        engine = AnalyticsEngine(db)
        summary = engine.get_full_summary()
        assert summary.success_rate == pytest.approx(80.0)

    def test_method_distribution(self, db):
        _insert_session(db, "d1", "yolo")
        _insert_session(db, "d2", "yolo")
        _insert_session(db, "d3", "contour")
        engine = AnalyticsEngine(db)
        dist = engine.get_method_distribution()
        assert dist.method_counts.get("yolo") == 2
        assert dist.method_counts.get("contour") == 1
        assert dist.total_sessions == 3

    def test_method_percentage(self, db):
        _insert_session(db, "e1", "yolo")
        _insert_session(db, "e2", "contour")
        engine = AnalyticsEngine(db)
        dist = engine.get_method_distribution()
        assert dist.get_percentage("yolo") == pytest.approx(50.0)

    def test_class_distribution(self, db):
        with db.session_scope() as sess:
            s = MeasurementSession(
                session_id="f1", name="YOLO", source_type="image",
                detection_method="yolo", created_at=datetime.datetime.utcnow(),
                status="complete",
            )
            sess.add(s)
            sess.flush()
            for cls, cnt in [("bottle", 3), ("cup", 2)]:
                for _ in range(cnt):
                    d = DetectionRecord(
                        session_fk=s.id, object_id=0,
                        class_name=cls, confidence=0.9,
                        bbox_x=0, bbox_y=0, bbox_width=10, bbox_height=10,
                        detection_method="yolo",
                        created_at=datetime.datetime.utcnow(),
                    )
                    sess.add(d)
        engine = AnalyticsEngine(db)
        cls_dist = engine.get_class_distribution()
        assert cls_dist.get("bottle") == 3
        assert cls_dist.get("cup") == 2

    def test_recent_activity_counts(self, db):
        with db.session_scope() as sess:
            for i in range(3):
                sess.add(MeasurementSession(
                    session_id=f"act_{i}", name=f"Act {i}",
                    source_type="image", detection_method="contour",
                    created_at=datetime.datetime.utcnow(),
                    status="complete",
                ))
        engine = AnalyticsEngine(db)
        activity = engine.get_recent_activity(days=30, period="daily")
        total_sessions = sum(cnt for _, cnt in activity.activity_data)
        assert total_sessions == 3

    def test_calibration_session_counts(self, db):
        with db.session_scope() as sess:
            from src.database.models import CalibrationRecord
            cal = CalibrationRecord(
                profile_id="cal_a1", name="A", method="scale",
                unit="cm", calibration_status="valid",
                created_at=datetime.datetime.utcnow(),
            )
            sess.add(cal)
            sess.flush()
            sess.add(MeasurementSession(
                session_id="cal_s1", name="Calibrated", source_type="image",
                detection_method="contour", created_at=datetime.datetime.utcnow(),
                status="complete", calibration_id=cal.id,
            ))
            sess.add(MeasurementSession(
                session_id="cal_s2", name="Uncalibrated", source_type="image",
                detection_method="contour", created_at=datetime.datetime.utcnow(),
                status="complete",
            ))
        engine = AnalyticsEngine(db)
        summary = engine.get_full_summary()
        assert summary.calibrated_sessions == 1
        assert summary.uncalibrated_sessions == 1


class TestStatisticsCalculatorUnitGrouping:
    """Statistics must group by unit and not mix cm with mm."""

    def test_separate_units_produce_separate_groups(self, db):
        pk = _insert_session(db, "unit_01")
        _insert_measurement(db, pk, 0, 5.0, 3.0, 15.0, unit="cm", area_unit="cm2")
        _insert_measurement(db, pk, 1, 50.0, 30.0, 1500.0, unit="mm", area_unit="mm2")

        with db.session_scope() as sess:
            calc = StatisticsCalculator(sess)
            by_unit = calc.compute_by_unit()

        assert "cm" in by_unit
        assert "mm" in by_unit
        assert by_unit["cm"].count == 1
        assert by_unit["mm"].count == 1

    def test_failed_measurements_excluded_from_stats(self, db):
        pk = _insert_session(db, "fail_01")
        _insert_measurement(db, pk, 0, 5.0, 3.0, 15.0, status="success")
        _insert_measurement(db, pk, 1, 99.0, 99.0, 9801.0, status="failed")

        with db.session_scope() as sess:
            calc = StatisticsCalculator(sess)
            by_unit = calc.compute_by_unit()

        assert "cm" in by_unit
        # Only success measurement should contribute
        assert by_unit["cm"].count == 1
        assert by_unit["cm"].avg_width == pytest.approx(5.0)

    def test_avg_width_height_area_correct(self, db):
        pk = _insert_session(db, "avg_01")
        _insert_measurement(db, pk, 0, 4.0, 2.0, 8.0,  unit="cm", area_unit="cm2")
        _insert_measurement(db, pk, 1, 6.0, 4.0, 24.0, unit="cm", area_unit="cm2")
        # avg_width = 5.0, avg_height = 3.0, avg_area = 16.0

        with db.session_scope() as sess:
            calc = StatisticsCalculator(sess)
            stats = calc.compute_overall()

        assert stats is not None
        assert stats.avg_width  == pytest.approx(5.0)
        assert stats.avg_height == pytest.approx(3.0)
        assert stats.avg_area   == pytest.approx(16.0)
        assert stats.min_area   == pytest.approx(8.0)
        assert stats.max_area   == pytest.approx(24.0)

    def test_compute_overall_prefers_requested_unit(self, db):
        pk = _insert_session(db, "pref_01")
        # Many cm measurements
        for i in range(5):
            _insert_measurement(db, pk, i, 5.0, 3.0, 15.0, unit="cm")
        # One mm measurement
        _insert_measurement(db, pk, 10, 50.0, 30.0, 1500.0, unit="mm")

        with db.session_scope() as sess:
            calc = StatisticsCalculator(sess)
            stats = calc.compute_overall(preferred_unit="mm")

        assert stats is not None
        assert stats.unit == "mm"
        assert stats.count == 1


class TestAnalyticsModels:

    def test_analytics_summary_as_dict(self):
        from src.analytics.analytics_models import (
            AnalyticsSummary, DimensionStats, MethodDistribution, SessionActivity,
        )
        summary = AnalyticsSummary(
            total_sessions=5,
            total_objects=20,
            total_measurements=18,
            successful_measurements=15,
            failed_measurements=3,
        )
        d = summary.as_dict()
        assert d["total_sessions"] == 5
        assert d["success_rate"] == pytest.approx(83.333, rel=1e-3)

    def test_dimension_stats_as_dict(self):
        from src.analytics.analytics_models import DimensionStats
        stats = DimensionStats(
            unit="cm", count=10, avg_width=5.0, avg_height=3.0,
            avg_area=15.0, min_area=5.0, max_area=30.0, area_unit="cm2",
        )
        d = stats.as_dict()
        assert d["unit"] == "cm"
        assert d["count"] == 10
        assert d["avg_width"] == pytest.approx(5.0)

    def test_method_distribution_percentage(self):
        from src.analytics.analytics_models import MethodDistribution
        dist = MethodDistribution(
            method_counts={"yolo": 3, "contour": 1},
            total_sessions=4,
        )
        assert dist.get_percentage("yolo") == pytest.approx(75.0)
        assert dist.get_percentage("contour") == pytest.approx(25.0)
        assert dist.get_percentage("unknown") == pytest.approx(0.0)

    def test_history_filter_as_dict(self):
        from src.history.history_filter import HistoryFilter
        from datetime import datetime, timedelta
        f = HistoryFilter(
            name_query="test",
            detection_method="yolo",
            date_from=datetime(2026, 1, 1),
        )
        d = f.as_dict()
        assert d["name_query"] == "test"
        assert d["detection_method"] == "yolo"
        assert "date_from" in d

    def test_history_filter_is_empty(self):
        from src.history.history_filter import HistoryFilter
        assert HistoryFilter().is_empty() is True
        assert HistoryFilter(name_query="x").is_empty() is False
