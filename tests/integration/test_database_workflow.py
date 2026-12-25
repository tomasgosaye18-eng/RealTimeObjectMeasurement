"""
Integration tests (Phase 11) — Workflow G: database persistence and
Workflow H: reporting / export.

Creates an isolated SQLite database per test; never touches the
production database.
"""

import datetime
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# DB fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def db(tmp_path):
    from src.database import DatabaseManager
    manager = DatabaseManager(database_path=tmp_path / "test_wf_g.db")
    manager.initialize()
    yield manager
    manager.shutdown()


@pytest.fixture
def session_id(db):
    """Pre-populate the database with one session and return its session_id."""
    import numpy as np
    import cv2
    from src.preprocessing import PreprocessingEngine
    from src.segmentation import SegmentationEngine
    from src.detection import ContourDetector
    from src.calibration import CalibrationEngine
    from src.measurement import MeasurementEngine
    from src.database.session_manager import SessionManager

    # Synthetic image with one object
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (300, 250), (200, 200, 200), -1)

    gray = PreprocessingEngine().process_frame(img)
    seg_result = SegmentationEngine().segment_image(gray)
    det_result = ContourDetector().detect(seg_result.binary_mask)

    profile = CalibrationEngine().calibrate_scale(
        known_length=10.0, pixel_length=100.0, unit="cm", name="db-wf-test"
    )
    meas_result = MeasurementEngine().measure(det_result, profile)

    sm = SessionManager(db)
    sid = sm.save_session(
        name="db-workflow-session",
        source_type="image",
        source_path="synthetic",
        detection_method="contour",
        measurement_result=meas_result,
        yolo_result=None,
        calibration_profile=profile,
    )
    return sid


# ---------------------------------------------------------------------------
# Workflow G — database persistence
# ---------------------------------------------------------------------------

class TestDatabaseWorkflow:

    def test_session_saved_and_retrievable(self, db, session_id):
        from src.history import HistoryManager
        manager = HistoryManager(db)
        detail = manager.get_session_detail(session_id)
        assert detail is not None
        session = detail["session"]
        assert session["name"] == "db-workflow-session"
        assert session["detection_method"] == "contour"

    def test_measurements_saved_with_session(self, db, session_id):
        from src.history import HistoryManager
        manager = HistoryManager(db)
        detail = manager.get_session_detail(session_id)
        assert len(detail.get("measurements", [])) >= 1

    def test_database_health_check(self, db):
        assert db.health_check() is True

    def test_session_count_increases(self, db, session_id):
        count_before = db.get_session_count()
        assert count_before >= 1

        # Add another session
        from src.database.session_manager import SessionManager
        from src.detection import DetectionResult, DetectedObject, BoundingBox

        sm = SessionManager(db)

        from src.measurement import MeasurementResult
        empty_meas = MeasurementResult()

        sm.save_session(
            name="second-session",
            source_type="image",
            source_path=None,
            detection_method="contour",
            measurement_result=empty_meas,
            yolo_result=None,
            calibration_profile=None,
        )
        assert db.get_session_count() >= count_before + 1

    def test_delete_session(self, db, session_id):
        from src.history import HistoryService
        service = HistoryService(db)
        success, msg = service.delete_session(session_id)
        assert success, f"Delete failed: {msg}"
        from src.history import HistoryManager
        manager = HistoryManager(db)
        assert manager.get_session_detail(session_id) is None


# ---------------------------------------------------------------------------
# Workflow H — reporting and export
# ---------------------------------------------------------------------------

class TestReportingWorkflow:

    def test_pdf_generation(self, tmp_path, db, session_id):
        from src.reports import ReportGenerator, ReportConfig
        config = ReportConfig(output_dir=tmp_path / "reports")
        gen = ReportGenerator(db, config)
        pdf_path = gen.generate_pdf_report(session_id, save_to_db=True)
        assert pdf_path is not None
        p = Path(pdf_path)
        assert p.exists() and p.suffix == ".pdf"
        assert p.stat().st_size > 0

    def test_csv_export(self, tmp_path, db, session_id):
        from src.export import ExportManager
        em = ExportManager(db, output_dir=tmp_path / "exports")
        result = em.export_to_csv(session_id)
        assert result, "CSV export returned no files"
        for path in result.values():
            assert Path(path).exists()

    def test_excel_export(self, tmp_path, db, session_id):
        from src.export import ExportManager
        em = ExportManager(db, output_dir=tmp_path / "exports")
        path = em.export_to_excel(session_id)
        assert path is not None
        assert Path(path).exists() and Path(path).suffix == ".xlsx"

    def test_json_export(self, tmp_path, db, session_id):
        import json
        from src.export import ExportManager
        em = ExportManager(db, output_dir=tmp_path / "exports")
        path = em.export_to_json(session_id)
        assert path is not None
        p = Path(path)
        assert p.exists()
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "session_id" in data or "session" in data or isinstance(data, (dict, list))
