"""
export.export_manager
---------------------
Unified export service coordinating CSV, Excel, and JSON exporters.

ExportManager is the recommended entry point for all export operations
from GUI components and other high-level consumers.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.database.database_manager import DatabaseManager
from src.export.csv_exporter import CSVExporter
from src.export.excel_exporter import ExcelExporter
from src.export.json_exporter import JSONExporter
from src.export.exceptions import ExportValidationError
from src.history.history_manager import HistoryManager

logger = logging.getLogger(__name__)


class ExportManager:
    """
    Unified service for all data export operations.
    
    Coordinates retrieval of session data and export to CSV, Excel, or JSON.
    
    Parameters
    ----------
    db_manager : DatabaseManager
        Initialized database manager.
    output_dir : Path or str, optional
        Base directory for exports. Defaults to 'results/exports'.
    
    Example
    -------
    >>> from src.database import DatabaseManager
    >>> from src.export import ExportManager
    >>> 
    >>> db = DatabaseManager()
    >>> db.initialize()
    >>> 
    >>> exporter = ExportManager(db)
    >>> csv_path = exporter.export_to_csv("session_abc123")
    >>> xlsx_path = exporter.export_to_excel("session_abc123")
    >>> json_path = exporter.export_to_json("session_abc123")
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        output_dir: Optional[Path | str] = None,
    ):
        self.db_manager = db_manager
        self.output_dir = Path(output_dir) if output_dir else Path("results/exports")
        self.history_manager = HistoryManager(db_manager)

        # Initialize format-specific exporters
        self.csv_exporter = CSVExporter(self.output_dir)
        self.excel_exporter = ExcelExporter(self.output_dir)
        self.json_exporter = JSONExporter(self.output_dir)

    # ------------------------------------------------------------------
    # Single-session exports
    # ------------------------------------------------------------------

    def export_to_csv(
        self,
        session_id: str,
        base_filename: Optional[str] = None,
    ) -> Optional[Dict[str, Path]]:
        """
        Export a session to CSV files.
        
        Generates separate CSV files for session summary, measurements,
        and detections.
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        base_filename : str, optional
            Base filename prefix. Auto-generated if None.
        
        Returns
        -------
        dict or None
            {file_type: path} — 'summary', 'measurements', 'detections',
            or None if the session is not found.
        """
        session_data = self._get_session_data(session_id)
        if session_data is None:
            return None

        try:
            return self.csv_exporter.export_session(session_data, base_filename)
        except Exception as e:
            logger.error("CSV export failed for session %s: %s", session_id, e)
            return None

    def export_to_excel(
        self,
        session_id: str,
        output_filename: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Export a session to an Excel workbook.
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        output_filename : str, optional
            Output filename. Auto-generated if None.
        
        Returns
        -------
        Path or None
            Path to the generated XLSX file, or None if the session is not found.
        """
        session_data = self._get_session_data(session_id)
        if session_data is None:
            return None

        try:
            return self.excel_exporter.export_session(session_data, output_filename)
        except Exception as e:
            logger.error("Excel export failed for session %s: %s", session_id, e)
            return None

    def export_to_json(
        self,
        session_id: str,
        output_filename: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Export a session to a JSON file.
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        output_filename : str, optional
            Output filename. Auto-generated if None.
        
        Returns
        -------
        Path or None
            Path to the generated JSON file, or None if the session is not found.
        """
        session_data = self._get_session_data(session_id)
        if session_data is None:
            return None

        try:
            return self.json_exporter.export_session(session_data, output_filename)
        except Exception as e:
            logger.error("JSON export failed for session %s: %s", session_id, e)
            return None

    # ------------------------------------------------------------------
    # Multi-session exports
    # ------------------------------------------------------------------

    def export_multiple_to_csv(
        self,
        session_ids: List[str],
        base_filename: Optional[str] = None,
    ) -> Optional[Dict[str, Path]]:
        """
        Export multiple sessions to combined CSV files.
        
        Parameters
        ----------
        session_ids : list[str]
            List of session identifiers.
        base_filename : str, optional
            Base filename prefix.
        
        Returns
        -------
        dict or None
            {file_type: path}, or None if no valid sessions are found.
        """
        sessions_data = self._get_multiple_sessions_data(session_ids)
        if not sessions_data:
            return None

        try:
            return self.csv_exporter.export_multiple_sessions(
                sessions_data, base_filename
            )
        except Exception as e:
            logger.error("Multi-session CSV export failed: %s", e)
            return None

    def export_multiple_to_excel(
        self,
        session_ids: List[str],
        output_filename: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Export multiple sessions to one Excel workbook.
        
        Parameters
        ----------
        session_ids : list[str]
            List of session identifiers.
        output_filename : str, optional
            Output filename.
        
        Returns
        -------
        Path or None
            Path to the generated XLSX file, or None if no valid sessions.
        """
        sessions_data = self._get_multiple_sessions_data(session_ids)
        if not sessions_data:
            return None

        try:
            return self.excel_exporter.export_multiple_sessions(
                sessions_data, output_filename
            )
        except Exception as e:
            logger.error("Multi-session Excel export failed: %s", e)
            return None

    def export_multiple_to_json(
        self,
        session_ids: List[str],
        output_filename: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Export multiple sessions to one JSON file.
        
        Parameters
        ----------
        session_ids : list[str]
            List of session identifiers.
        output_filename : str, optional
            Output filename.
        
        Returns
        -------
        Path or None
            Path to the generated JSON file, or None if no valid sessions.
        """
        sessions_data = self._get_multiple_sessions_data(session_ids)
        if not sessions_data:
            return None

        try:
            return self.json_exporter.export_multiple_sessions(
                sessions_data, output_filename
            )
        except Exception as e:
            logger.error("Multi-session JSON export failed: %s", e)
            return None

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def export_all_formats(
        self,
        session_id: str,
    ) -> Dict[str, Any]:
        """
        Export a session to all supported formats (CSV, Excel, JSON).
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        
        Returns
        -------
        dict
            {'csv': dict, 'excel': Path, 'json': Path}
            Any failed exports are None.
        """
        return {
            "csv": self.export_to_csv(session_id),
            "excel": self.export_to_excel(session_id),
            "json": self.export_to_json(session_id),
        }

    def get_output_directory(self) -> Path:
        """Return the configured export output directory."""
        return self.output_dir

    def session_exists(self, session_id: str) -> bool:
        """Check if a session exists in the database."""
        return self.history_manager.session_exists(session_id)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_session_data(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve session data for export.
        
        Returns None if the session is not found.
        """
        session_data = self.history_manager.get_session_detail(session_id)
        if session_data is None:
            logger.warning("Session not found for export: %s", session_id)
            return None
        return session_data

    def _get_multiple_sessions_data(
        self, session_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Retrieve data for multiple sessions.
        
        Silently skips sessions that are not found.
        """
        sessions_data = []
        for session_id in session_ids:
            data = self._get_session_data(session_id)
            if data is not None:
                sessions_data.append(data)
        return sessions_data
