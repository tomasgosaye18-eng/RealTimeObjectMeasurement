"""
Tests for CSV, Excel, and JSON exporters — Phase 10.
Uses minimal session_data dicts to avoid GUI/DB dependencies.
"""

import json
import pytest
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Shared fixture: minimal session data dict
# ---------------------------------------------------------------------------

@pytest.fixture
def session_data():
    """Minimal but complete session_data dict matching HistoryManager output."""
    return {
        "session": {
            "id": 1,
            "session_id": "session_test_001",
            "name": "Export Test Session",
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
            "notes": "Test notes",
        },
        "calibration": {
            "id": 1,
            "profile_id": "cal_001",
            "name": "Scale Cal",
            "method": "scale",
            "unit": "cm",
            "pixels_per_unit": 50.0,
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
        "detections": [
            {
                "id": 1, "session_fk": 1, "object_id": 0,
                "class_id": 39, "class_name": "bottle", "confidence": 0.91,
                "bbox_x": 100, "bbox_y": 80, "bbox_width": 120, "bbox_height": 160,
                "detection_method": "yolo", "processing_time_ms": 25.0,
                "created_at": datetime.utcnow().isoformat(),
            },
        ],
        "reports": [],
        "summary": {
            "total_objects": 2, "measured_count": 2,
            "failed_count": 0, "has_detections": True,
            "has_calibration": True, "has_reports": False,
        },
    }


# ---------------------------------------------------------------------------
# CSV Exporter
# ---------------------------------------------------------------------------

class TestCSVExporter:

    def test_export_session_creates_three_files(self, tmp_path, session_data):
        from src.export.csv_exporter import CSVExporter
        exporter = CSVExporter(output_dir=tmp_path)
        result = exporter.export_session(session_data)
        assert "summary" in result
        assert "measurements" in result
        assert "detections" in result
        assert result["summary"].exists()
        assert result["measurements"].exists()
        assert result["detections"].exists()

    def test_measurements_csv_has_correct_rows(self, tmp_path, session_data):
        from src.export.csv_exporter import CSVExporter
        import csv
        exporter = CSVExporter(output_dir=tmp_path)
        result = exporter.export_session(session_data)
        with open(result["measurements"], encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        widths = {float(r["width"]) for r in rows}
        assert 5.12 in widths
        assert 4.0 in widths

    def test_measurements_csv_has_all_required_columns(self, tmp_path, session_data):
        from src.export.csv_exporter import CSVExporter
        import csv
        exporter = CSVExporter(output_dir=tmp_path)
        result = exporter.export_session(session_data)
        with open(result["measurements"], encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames
        for col in ["object_id", "width", "height", "area", "length_unit", "measurement_status"]:
            assert col in headers, f"Missing column: {col}"

    def test_detections_csv_has_confidence(self, tmp_path, session_data):
        from src.export.csv_exporter import CSVExporter
        import csv
        exporter = CSVExporter(output_dir=tmp_path)
        result = exporter.export_session(session_data)
        with open(result["detections"], encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert float(rows[0]["confidence"]) == pytest.approx(0.91)

    def test_missing_optional_field_is_empty_string(self, tmp_path, session_data):
        from src.export.csv_exporter import CSVExporter
        import csv
        # Set optional field to None
        session_data["measurements"][0]["center_x_plane"] = None
        exporter = CSVExporter(output_dir=tmp_path)
        result = exporter.export_session(session_data)
        with open(result["measurements"], encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert rows[0]["center_x_plane"] == ""   # empty string, not "None"

    def test_export_multiple_sessions(self, tmp_path, session_data):
        from src.export.csv_exporter import CSVExporter
        import csv
        sd2 = dict(session_data)
        sd2["session"] = dict(session_data["session"])
        sd2["session"]["session_id"] = "session_002"
        sd2["session"]["name"] = "Session Two"
        exporter = CSVExporter(output_dir=tmp_path)
        result = exporter.export_multiple_sessions([session_data, sd2])
        with open(result["sessions"], encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2

    def test_invalid_output_dir_raises(self, tmp_path, session_data):
        from src.export.csv_exporter import CSVExporter
        from src.export.exceptions import ExportValidationError
        # Read-only path simulation: pass a file path as the output dir
        fake_dir = tmp_path / "actually_a_file.txt"
        fake_dir.write_text("I am a file")
        exporter = CSVExporter(output_dir=fake_dir)
        with pytest.raises(Exception):
            exporter.export_session(session_data)


# ---------------------------------------------------------------------------
# Excel Exporter
# ---------------------------------------------------------------------------

class TestExcelExporter:

    def test_export_creates_xlsx_file(self, tmp_path, session_data):
        from src.export.excel_exporter import ExcelExporter
        exporter = ExcelExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        assert path.exists()
        assert path.suffix == ".xlsx"

    def test_workbook_has_expected_sheets(self, tmp_path, session_data):
        from src.export.excel_exporter import ExcelExporter
        from openpyxl import load_workbook
        exporter = ExcelExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        wb = load_workbook(str(path))
        for sheet in [
            "Session Summary", "Object Measurements",
            "Detection Records", "Calibration Info", "Statistics",
        ]:
            assert sheet in wb.sheetnames, f"Missing sheet: {sheet}"

    def test_measurements_sheet_has_data_rows(self, tmp_path, session_data):
        from src.export.excel_exporter import ExcelExporter
        from openpyxl import load_workbook
        exporter = ExcelExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        wb = load_workbook(str(path))
        ws = wb["Object Measurements"]
        # Row 1 = headers, rows 2+ = data
        assert ws.max_row >= 3   # header + 2 measurement rows

    def test_header_row_is_bold(self, tmp_path, session_data):
        from src.export.excel_exporter import ExcelExporter
        from openpyxl import load_workbook
        exporter = ExcelExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        wb = load_workbook(str(path))
        ws = wb["Object Measurements"]
        assert ws.cell(row=1, column=1).font.bold is True

    def test_no_calibration_handled_gracefully(self, tmp_path, session_data):
        from src.export.excel_exporter import ExcelExporter
        session_data["calibration"] = None
        exporter = ExcelExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        assert path.exists()

    def test_export_multiple_creates_combined_sheets(self, tmp_path, session_data):
        from src.export.excel_exporter import ExcelExporter
        from openpyxl import load_workbook
        sd2 = dict(session_data)
        sd2["session"] = dict(session_data["session"])
        sd2["session"]["session_id"] = "session_002"
        exporter = ExcelExporter(output_dir=tmp_path)
        path = exporter.export_multiple_sessions([session_data, sd2])
        wb = load_workbook(str(path))
        assert "Sessions" in wb.sheetnames
        assert "All Measurements" in wb.sheetnames
        assert "All Detections" in wb.sheetnames
        ws = wb["Sessions"]
        assert ws.max_row >= 3   # header + 2 sessions


# ---------------------------------------------------------------------------
# JSON Exporter
# ---------------------------------------------------------------------------

class TestJSONExporter:

    def test_export_creates_valid_json(self, tmp_path, session_data):
        from src.export.json_exporter import JSONExporter
        exporter = JSONExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        assert path.exists()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, dict)

    def test_json_contains_all_top_level_keys(self, tmp_path, session_data):
        from src.export.json_exporter import JSONExporter
        exporter = JSONExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for key in ["export_metadata", "session", "calibration", "measurements",
                    "detections", "reports", "summary"]:
            assert key in data, f"Missing key: {key}"

    def test_json_measurements_count(self, tmp_path, session_data):
        from src.export.json_exporter import JSONExporter
        exporter = JSONExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert len(data["measurements"]) == 2

    def test_json_numeric_types_correct(self, tmp_path, session_data):
        from src.export.json_exporter import JSONExporter
        exporter = JSONExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        m = data["measurements"][0]
        assert isinstance(m["width"], float)
        assert isinstance(m["object_id"], int)

    def test_json_export_metadata_has_timestamp(self, tmp_path, session_data):
        from src.export.json_exporter import JSONExporter
        exporter = JSONExporter(output_dir=tmp_path)
        path = exporter.export_session(session_data)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert "timestamp" in data["export_metadata"]

    def test_export_multiple_sessions(self, tmp_path, session_data):
        from src.export.json_exporter import JSONExporter
        sd2 = dict(session_data)
        sd2["session"] = dict(session_data["session"])
        sd2["session"]["session_id"] = "session_003"
        exporter = JSONExporter(output_dir=tmp_path)
        path = exporter.export_multiple_sessions([session_data, sd2])
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["export_metadata"]["session_count"] == 2
        assert len(data["sessions"]) == 2


# ---------------------------------------------------------------------------
# Export Manager integration
# ---------------------------------------------------------------------------

class TestExportManager:

    def test_export_all_formats(self, tmp_path):
        from src.database.database_manager import DatabaseManager
        from src.database.session_manager import SessionManager
        from src.export.export_manager import ExportManager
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
            name="Export All Test", source_type="image",
            detection_method="contour", measurement_result=result,
        )

        exporter = ExportManager(db, output_dir=tmp_path / "exports")
        exports = exporter.export_all_formats(sid)

        assert exports["csv"] is not None
        assert exports["excel"] is not None and exports["excel"].exists()
        assert exports["json"] is not None and exports["json"].exists()
        db.shutdown()

    def test_export_nonexistent_session_returns_none(self, tmp_path):
        from src.database.database_manager import DatabaseManager
        from src.export.export_manager import ExportManager
        db = DatabaseManager(database_path=tmp_path / "test.db")
        db.initialize()
        exporter = ExportManager(db, output_dir=tmp_path / "exports")
        assert exporter.export_to_csv("no_such_session") is None
        assert exporter.export_to_excel("no_such_session") is None
        assert exporter.export_to_json("no_such_session") is None
        db.shutdown()
