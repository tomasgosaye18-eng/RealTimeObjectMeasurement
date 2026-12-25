"""
Tests for src.database.database_manager — Phase 10.

All tests use temporary SQLite databases via the tmp_path fixture.
The production database is never touched.
"""

import pytest
from pathlib import Path

from src.database.database_manager import DatabaseManager
from src.database.exceptions import DatabaseConnectionError


class TestDatabaseManagerInit:
    """DatabaseManager initialization."""

    def test_initialize_creates_db_file(self, tmp_path):
        db_path = tmp_path / "test.db"
        db = DatabaseManager(database_path=db_path)
        db.initialize()
        assert db_path.exists()
        db.shutdown()

    def test_initialize_is_idempotent(self, tmp_path):
        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()
        db.initialize()   # second call must not raise
        db.shutdown()

    def test_health_check_passes_after_init(self, tmp_path):
        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()
        assert db.health_check() is True
        db.shutdown()

    def test_health_check_fails_before_init(self, tmp_path):
        db = DatabaseManager(database_path=tmp_path / "test.db")
        assert db.health_check() is False

    def test_shutdown_is_safe_to_call_twice(self, tmp_path):
        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()
        db.shutdown()
        db.shutdown()   # must not raise

    def test_session_count_zero_on_fresh_db(self, tmp_path):
        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()
        assert db.get_session_count() == 0
        db.shutdown()


class TestTableCreation:
    """All expected tables are created on initialization."""

    def test_all_tables_exist(self, tmp_path):
        from sqlalchemy import inspect
        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()
        inspector = inspect(db.engine)
        tables = inspector.get_table_names()
        for expected in [
            "measurement_sessions",
            "object_measurements",
            "detection_records",
            "calibration_records",
            "report_records",
        ]:
            assert expected in tables, f"Missing table: {expected}"
        db.shutdown()


class TestSessionScope:
    """session_scope context manager."""

    def test_commit_on_success(self, tmp_path):
        from src.database.models import MeasurementSession
        import uuid, datetime
        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()

        sid = "session_" + uuid.uuid4().hex[:12]
        with db.session_scope() as sess:
            rec = MeasurementSession(
                session_id=sid,
                name="Commit Test",
                source_type="image",
                detection_method="contour",
                created_at=datetime.datetime.utcnow(),
            )
            sess.add(rec)

        # Verify persisted in a new scope
        with db.session_scope() as sess:
            found = sess.query(MeasurementSession).filter_by(session_id=sid).first()
            assert found is not None
            assert found.name == "Commit Test"
        db.shutdown()

    def test_rollback_on_exception(self, tmp_path):
        from src.database.models import MeasurementSession
        from src.database.exceptions import DatabaseError
        import uuid, datetime
        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()

        sid = "session_" + uuid.uuid4().hex[:12]
        with pytest.raises(DatabaseError):
            with db.session_scope() as sess:
                rec = MeasurementSession(
                    session_id=sid,
                    name="Rollback Test",
                    source_type="image",
                    detection_method="contour",
                    created_at=datetime.datetime.utcnow(),
                )
                sess.add(rec)
                raise ValueError("Intentional error")

        # Must NOT be persisted
        with db.session_scope() as sess:
            found = sess.query(MeasurementSession).filter_by(session_id=sid).first()
            assert found is None
        db.shutdown()

    def test_raises_before_init(self, tmp_path):
        db = DatabaseManager(database_path=tmp_path / "test.db")
        with pytest.raises(DatabaseConnectionError):
            with db.session_scope() as sess:
                pass
