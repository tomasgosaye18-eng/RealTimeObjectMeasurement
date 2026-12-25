"""
reports
-------
Phase 10 — Professional PDF and structured report generation.

This package generates presentation-quality PDF reports for measurement
sessions using ReportLab. Reports include session metadata, measurement
tables, statistics, and optional visualizations.

Public API
----------
ReportGenerator
    Main entry point for generating all report types.
PDFGenerator
    PDF-specific report generator using ReportLab.
ReportManager
    High-level report management and file operations.
ReportConfig
    Configuration for report generation.

Usage
-----
    from src.reports import ReportGenerator, ReportConfig
    from src.database import DatabaseManager
    
    db = DatabaseManager()
    db.initialize()
    
    config = ReportConfig(
        output_dir="results/reports",
        include_images=True,
        include_statistics=True,
    )
    
    generator = ReportGenerator(db, config)
    report_path = generator.generate_pdf_report(session_id="session_abc123")
"""

from src.reports.report_generator import ReportGenerator
from src.reports.pdf_generator import PDFGenerator
from src.reports.report_config import ReportConfig
from src.reports.report_manager import ReportManager

__all__ = [
    "ReportGenerator",
    "PDFGenerator",
    "ReportConfig",
    "ReportManager",
]
