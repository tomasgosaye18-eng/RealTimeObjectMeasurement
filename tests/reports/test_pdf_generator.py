"""
Tests for src.reports.pdf_generator and report_generator — Phase 10.
"""

import pytest
from datetime import datetime
from pathlib import Path


@pytest.fixture
def session_data():
    """Minimal session_data dict suitable for PDF generation."""
    return {
        "session": {
            "id": 1,
            "session_id": "session_pdf_001",
            "name": "PDF Test Session",
            "created_at": datetime.utcnow().isoformat(),
            "source_type": "image",
            "source_path": "/tmp/test.jpg",
            "detection_method": "yolo",
            "calibration_id": None,
            "total_objects": 2,
            "measured_count": 2,
            "failed_count": 0,
            "processing_time_ms": 42.5,
            "status": "complete",
            "notes": None,
        },
        "calibration": {
            "id": 1, "profile_id": "cal_p01",
            "name": "Scale Cal", "method": "scale",
            "unit": "cm", "pixels_per_unit": 50.0,
            "calibration_status": "valid",
            "created_at": datetime.utcnow().isoformat(),
        },
        "measurements": [
            {
                "id": 1, "session_fk": 1, "object_id": 0,
                "class_name": "bottle", "detection_method": "yolo",
                "width": 5.12, "height": 3.84, "area": 19.66, "perimeter": 17.92,
                "length_unit": "cm", "area_unit": "cm2",
                "center_x_px": 320.0, "center_y_px": 240.0,
                "center_x_plane": None, "center_y_plane": None,
                "measurement_method": "scale", "measurement_status": "success",
                "validation_messages": [], "detection_confidence": 0.91,
                "created_at": datetime.utcnow().isoformat(),
            },
            {
                "id": 2, "session_fk": 1, "object_id": 1,
                "class_name": "cup", "detection_method": "yolo",
                "width": 4.00, "height": 6.00, "area": 24.00, "perimeter": 20.00,
                "length_unit": "cm", "area_unit": "cm2",
                "center_x_px": 150.0, "center_y_px": 200.0,
                "center_x_plane": None, "center_y_plane": None,
                "measurement_method": "scale", "measurement_status": "success",
                "validation_messages": [], "detection_confidence": 0.85,
                "created_at": datetime.utcnow().isoformat(),
            },
        ],
        "detections": [],
        "reports": [],
        "summary": {
            "total_objects": 2, "measured_count": 2, "failed_count": 0,
            "has_detections": False, "has_calibration": True, "has_reports": False,
        },
    }


class TestPDFGenerator:

    def test_generate_creates_pdf_file(self, tmp_path, session_data):
        from src.reports.pdf_generator import PDFGenerator
        from src.reports.report_config import ReportConfig
        config = ReportConfig(output_dir=tmp_path)
        gen = PDFGenerator(config)
        path = gen.generate(session_data, tmp_path / "test_report.pdf")
        assert path.exists()
        assert path.suffix == ".pdf"

    def test_pdf_has_nonzero_size(self, tmp_path, session_data):
        from src.reports.pdf_generator import PDFGenerator
        from src.reports.report_config import ReportConfig
        config = ReportConfig(output_dir=tmp_path)
        gen = PDFGenerator(config)
        path = gen.generate(session_data, tmp_path / "test_report.pdf")
        assert path.stat().st_size > 1000   # real PDF, not empty

    def test_generate_empty_measurements(self, tmp_path, session_data):
        """PDF generation must succeed even when measurements list is empty."""
        from src.reports.pdf_generator import PDFGenerator
        from src.reports.report_config import ReportConfig
        session_data["measurements"] = []
        session_data["session"]["total_objects"] = 0
        session_data["session"]["measured_count"] = 0
        config = ReportConfig(output_dir=tmp_path)
        gen = PDFGenerator(config)
        path = gen.generate(session_data, tmp_path / "empty_report.pdf")
        assert path.exists()

    def test_generate_no_calibration(self, tmp_path, session_data):
        """PDF generation must succeed when calibration is None."""
        from src.reports.pdf_generator import PDFGenerator
        from src.reports.report_config import ReportConfig
        session_data["calibration"] = None
        config = ReportConfig(output_dir=tmp_path)
        gen = PDFGenerator(config)
        path = gen.generate(session_data, tmp_path / "no_cal_report.pdf")
        assert path.exists()

    def test_generate_many_rows(self, tmp_path, session_data):
        """PDF must handle large measurement tables without raising."""
        from src.reports.pdf_generator import PDFGenerator
        from src.reports.report_config import ReportConfig
        # Extend to 60 measurement rows (exceeds one page)
        base = session_data["measurements"][0]
        big_list = []
        for i in range(60):
            row = dict(base)
            row["id"] = i
            row["object_id"] = i
            big_list.append(row)
        session_data["measurements"] = big_list
        config = ReportConfig(output_dir=tmp_path)
        gen = PDFGenerator(config)
        path = gen.generate(session_data, tmp_path / "large_report.pdf")
        assert path.exists()
        assert path.stat().st_size > 2000

    def test_statistics_excluded_when_no_successful_measurements(self, tmp_path, session_data):
        """Statistics section must not raise when all measurements failed."""
        from src.reports.pdf_generator import PDFGenerator
        from src.reports.report_config import ReportConfig
        for m in session_data["measurements"]:
            m["measurement_status"] = "failed"
            m["width"] = None
            m["height"] = None
            m["area"] = None
        config = ReportConfig(output_dir=tmp_path, include_statistics=True)
        gen = PDFGenerator(config)
        path = gen.generate(session_data, tmp_path / "failed_stats_report.pdf")
        assert path.exists()

    def test_invalid_output_path_raises(self, tmp_path, session_data):
        from src.reports.pdf_generator import PDFGenerator
        from src.reports.report_config import ReportConfig
        # Non-existent directory several levels deep should be created automatically
        deep = tmp_path / "a" / "b" / "c" / "report.pdf"
        config = ReportConfig(output_dir=tmp_path)
        gen = PDFGenerator(config)
        path = gen.generate(session_data, deep)
        assert path.exists()


class TestReportGenerator:

    def test_generate_pdf_report_via_generator(self, tmp_path):
        from src.database.database_manager import DatabaseManager
        from src.database.session_manager import SessionManager
        from src.reports.report_generator import ReportGenerator
        from src.reports.report_config import ReportConfig
        from src.measurement.measurement_result import (
            MeasurementResult, ObjectMeasurement as ObjM, MeasurementStatus,
        )

        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()

        m = ObjM(
            object_id=0, width=5.0, height=3.0, area=15.0, perimeter=16.0,
            length_unit="cm", area_unit="cm2", center_x_px=0.0, center_y_px=0.0,
            measurement_method="scale", status=MeasurementStatus.SUCCESS,
        )
        result = MeasurementResult(
            measurements=[m], total_objects=1, successful_count=1, failed_count=0,
        )
        sm = SessionManager(db)
        sid = sm.save_session(
            name="Gen Test", source_type="image",
            detection_method="contour", measurement_result=result,
        )

        config = ReportConfig(output_dir=tmp_path / "reports")
        gen = ReportGenerator(db, config)
        pdf_path = gen.generate_pdf_report(sid, save_to_db=False)
        assert pdf_path is not None
        assert pdf_path.exists()
        db.shutdown()

    def test_generate_nonexistent_session_returns_none(self, tmp_path):
        from src.database.database_manager import DatabaseManager
        from src.reports.report_generator import ReportGenerator
        from src.reports.report_config import ReportConfig

        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()
        config = ReportConfig(output_dir=tmp_path / "reports")
        gen = ReportGenerator(db, config)
        result = gen.generate_pdf_report("no_such_session")
        assert result is None
        db.shutdown()


class TestReportConfig:

    def test_default_config_values(self):
        from src.reports.report_config import ReportConfig
        config = ReportConfig()
        assert config.page_size == "A4"
        assert config.orientation == "portrait"
        assert config.include_statistics is True

    def test_ensure_output_dir_creates_directory(self, tmp_path):
        from src.reports.report_config import ReportConfig
        new_dir = tmp_path / "new_reports"
        config = ReportConfig(output_dir=new_dir)
        config.ensure_output_dir()
        assert new_dir.exists()

    def test_as_dict_contains_all_keys(self):
        from src.reports.report_config import ReportConfig
        config = ReportConfig()
        d = config.as_dict()
        for key in ["output_dir", "include_images", "include_statistics",
                    "page_size", "orientation", "title"]:
            assert key in d
