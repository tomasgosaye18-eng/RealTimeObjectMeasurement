"""
export
------
Phase 10 — Multi-format data export system.

This package provides exporters for measurement session data in
CSV, Excel (XLSX), and JSON formats. All exporters use the same
structured session data from the history module.

Public API
----------
ExportManager
    Main entry point for all export operations.
CSVExporter
    Export to CSV format.
ExcelExporter
    Export to Excel XLSX format with multiple sheets.
JSONExporter
    Export to structured JSON format.
ExportError, ExportValidationError
    Custom exception hierarchy.

Usage
-----
    from src.export import ExportManager
    from src.database import DatabaseManager
    
    db = DatabaseManager()
    db.initialize()
    
    manager = ExportManager(db, output_dir="results/exports")
    
    # Export single session to all formats
    csv_path = manager.export_to_csv(session_id="session_abc123")
    xlsx_path = manager.export_to_excel(session_id="session_abc123")
    json_path = manager.export_to_json(session_id="session_abc123")
    
    # Export multiple sessions to Excel with aggregation
    xlsx_path = manager.export_multiple_to_excel(
        session_ids=["session_1", "session_2"]
    )
"""

from src.export.export_manager import ExportManager
from src.export.csv_exporter import CSVExporter
from src.export.excel_exporter import ExcelExporter
from src.export.json_exporter import JSONExporter
from src.export.exceptions import ExportError, ExportValidationError

__all__ = [
    "ExportManager",
    "CSVExporter",
    "ExcelExporter",
    "JSONExporter",
    "ExportError",
    "ExportValidationError",
]
