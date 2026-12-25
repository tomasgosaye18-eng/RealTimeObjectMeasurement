"""
reports.report_manager
----------------------
High-level report management and file operations.

ReportManager handles listing, opening, and cleaning up report files.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.database.database_manager import DatabaseManager
from src.database.models import MeasurementSession, ReportRecord

logger = logging.getLogger(__name__)


class ReportManager:
    """
    Manages generated report files and database records.
    
    Parameters
    ----------
    db_manager : DatabaseManager
        Initialized database manager.
    output_dir : Path or str, optional
        Directory to scan for report files.
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        output_dir: Optional[Path | str] = None,
    ):
        self.db_manager = db_manager
        self.output_dir = Path(output_dir) if output_dir else Path("results/reports")

    def get_reports_for_session(
        self,
        session_id: str,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve all report records for a session.
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        
        Returns
        -------
        list[dict]
            Report records as dicts with 'exists' key indicating
            whether the file is still on disk.
        """
        try:
            with self.db_manager.session_scope() as db_session:
                session = (
                    db_session
                    .query(MeasurementSession)
                    .filter_by(session_id=session_id)
                    .first()
                )

                if session is None:
                    return []

                reports = (
                    db_session
                    .query(ReportRecord)
                    .filter_by(session_fk=session.id)
                    .order_by(ReportRecord.created_at.desc())
                    .all()
                )

                result = []
                for r in reports:
                    d = r.as_dict()
                    d["exists"] = Path(r.file_path).is_file()
                    result.append(d)

                return result

        except Exception as e:
            logger.error("Failed to get reports for session: %s", e)
            return []

    def get_all_reports(
        self,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Retrieve all report records across all sessions.
        
        Returns
        -------
        (list[dict], total_count)
        """
        try:
            with self.db_manager.session_scope() as db_session:
                query = (
                    db_session
                    .query(ReportRecord)
                    .order_by(ReportRecord.created_at.desc())
                )

                total_count = query.count()
                offset = (max(1, page) - 1) * page_size
                reports = query.offset(offset).limit(page_size).all()

                result = []
                for r in reports:
                    d = r.as_dict()
                    d["exists"] = Path(r.file_path).is_file()
                    result.append(d)

                return result, total_count

        except Exception as e:
            logger.error("Failed to get all reports: %s", e)
            return [], 0

    def report_file_exists(self, file_path: str) -> bool:
        """Check whether a report file is accessible on disk."""
        return Path(file_path).is_file()

    def open_report_file(self, file_path: str) -> Tuple[bool, str]:
        """
        Open a report file with the system's default application.
        
        Parameters
        ----------
        file_path : str
            Path to the report file.
        
        Returns
        -------
        (success: bool, message: str)
        """
        path = Path(file_path)
        if not path.is_file():
            return False, f"File not found: {file_path}"

        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(path)], check=True)
            else:
                subprocess.run(["xdg-open", str(path)], check=True)

            return True, f"Opened: {path.name}"

        except Exception as e:
            logger.error("Failed to open report: %s", e)
            return False, f"Cannot open file: {e}"

    def open_output_directory(self, path: Optional[str] = None) -> Tuple[bool, str]:
        """
        Open the reports output directory in the file manager.
        
        Parameters
        ----------
        path : str, optional
            Directory to open. Defaults to configured output_dir.
        
        Returns
        -------
        (success: bool, message: str)
        """
        target_dir = Path(path) if path else self.output_dir

        if not target_dir.exists():
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                return False, f"Cannot create directory: {e}"

        try:
            if sys.platform == "win32":
                os.startfile(str(target_dir))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(target_dir)], check=True)
            else:
                subprocess.run(["xdg-open", str(target_dir)], check=True)

            return True, f"Opened: {target_dir}"

        except Exception as e:
            logger.error("Failed to open directory: %s", e)
            return False, f"Cannot open directory: {e}"

    def delete_report_record(
        self,
        report_id: int,
        delete_file: bool = False,
    ) -> Tuple[bool, str]:
        """
        Delete a report record from the database.
        
        Parameters
        ----------
        report_id : int
            Primary key of the report record.
        delete_file : bool
            If True, also delete the file from disk.
        
        Returns
        -------
        (success: bool, message: str)
        """
        try:
            with self.db_manager.session_scope() as db_session:
                report = (
                    db_session
                    .query(ReportRecord)
                    .filter_by(id=report_id)
                    .first()
                )

                if report is None:
                    return False, f"Report record not found: {report_id}"

                file_path = report.file_path
                db_session.delete(report)

                # Optionally delete the file
                if delete_file and file_path:
                    target = Path(file_path)
                    if target.is_file():
                        target.unlink()
                        logger.info("Deleted report file: %s", file_path)

                return True, "Report record deleted."

        except Exception as e:
            logger.error("Failed to delete report record: %s", e)
            return False, f"Delete failed: {e}"

    def get_output_directory(self) -> Path:
        """Return the configured report output directory."""
        return self.output_dir

    def scan_for_orphaned_files(self) -> List[Path]:
        """
        Find report files on disk with no corresponding database record.
        
        Returns
        -------
        list[Path]
            Paths to orphaned report files.
        """
        if not self.output_dir.exists():
            return []

        # Collect all files in output directory
        all_files = set(self.output_dir.glob("**/*"))
        all_files = {f for f in all_files if f.is_file()}

        try:
            with self.db_manager.session_scope() as db_session:
                db_paths = set(
                    Path(r.file_path)
                    for r in db_session.query(ReportRecord).all()
                )

            orphaned = all_files - db_paths
            return sorted(orphaned)

        except Exception as e:
            logger.error("Failed to scan for orphaned files: %s", e)
            return []
