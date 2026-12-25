"""
reports.report_generator
------------------------
Main entry point for generating all report types.

ReportGenerator coordinates PDF generation and database record creation.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.database.database_manager import DatabaseManager
from src.database.models import ReportRecord
from src.history.history_manager import HistoryManager
from src.reports.pdf_generator import PDFGenerator
from src.reports.report_config import ReportConfig

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Main report generation service.
    
    Generates PDF reports and records them in the database.
    
    Parameters
    ----------
    db_manager : DatabaseManager
        Initialized database manager.
    config : ReportConfig, optional
        Report configuration. Defaults to ReportConfig().
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        config: Optional[ReportConfig] = None,
    ):
        self.db_manager = db_manager
        self.config = config or ReportConfig()
        self.history_manager = HistoryManager(db_manager)
        self.pdf_generator = PDFGenerator(self.config)

    def generate_pdf_report(
        self,
        session_id: str,
        output_filename: Optional[str] = None,
        save_to_db: bool = True,
    ) -> Optional[Path]:
        """
        Generate a PDF report for a measurement session.
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        output_filename : str, optional
            Custom filename for the report. If None, auto-generates
            based on session name and timestamp.
        save_to_db : bool
            If True, record the report in the database.
        
        Returns
        -------
        Path or None
            Absolute path to the generated report, or None if generation failed.
        """
        try:
            # 1. Retrieve session data
            session_data = self.history_manager.get_session_detail(session_id)
            if session_data is None:
                logger.error("Session not found: %s", session_id)
                return None

            session = session_data["session"]

            # 2. Build output filename
            if output_filename is None:
                session_name_safe = self._sanitize_filename(session["name"])
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_filename = f"report_{session_name_safe}_{timestamp}.pdf"

            # 3. Ensure output directory exists
            self.config.ensure_output_dir()
            output_path = self.config.output_dir / output_filename

            # 4. Generate PDF
            generated_path = self.pdf_generator.generate(session_data, output_path)

            logger.info(
                "Generated PDF report for session %s: %s",
                session_id,
                generated_path,
            )

            # 5. Record in database
            if save_to_db:
                self._record_report(
                    session_id,
                    output_filename,
                    generated_path,
                    "pdf",
                )

            return generated_path

        except Exception as e:
            logger.error("Failed to generate PDF report: %s", e)
            return None

    def _record_report(
        self,
        session_id: str,
        report_name: str,
        file_path: Path,
        report_format: str,
    ) -> None:
        """Record a generated report in the database."""
        try:
            with self.db_manager.session_scope() as db_session:
                # Get session FK
                from src.database.models import MeasurementSession
                session = (
                    db_session
                    .query(MeasurementSession)
                    .filter_by(session_id=session_id)
                    .first()
                )

                if session is None:
                    logger.warning("Cannot record report: session not found")
                    return

                # Create report record
                report = ReportRecord(
                    session_fk=session.id,
                    report_name=report_name,
                    report_format=report_format,
                    file_path=str(file_path),
                    status="generated",
                )
                db_session.add(report)

            logger.debug("Recorded report: %s", report_name)

        except Exception as e:
            logger.error("Failed to record report in database: %s", e)

    def _sanitize_filename(self, name: str) -> str:
        """Remove or replace characters unsafe for filenames."""
        # Replace spaces and special characters
        safe = name.replace(" ", "_")
        safe = "".join(c for c in safe if c.isalnum() or c in ("_", "-"))
        # Limit length
        return safe[:50]

    def generate_reports_for_multiple(
        self, session_ids: list[str]
    ) -> dict[str, Path]:
        """
        Generate PDF reports for multiple sessions.
        
        Parameters
        ----------
        session_ids : list[str]
            List of session identifiers.
        
        Returns
        -------
        dict
            {session_id: report_path} for successful generations.
        """
        results = {}
        for session_id in session_ids:
            path = self.generate_pdf_report(session_id)
            if path:
                results[session_id] = path
        return results
