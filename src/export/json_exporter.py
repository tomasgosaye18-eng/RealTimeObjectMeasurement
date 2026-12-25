"""
export.json_exporter
--------------------
Export measurement session data to structured JSON format.

Produces valid, indented JSON files that preserve the full data
structure including nested relationships.

Useful for programmatic consumption, archival, and data exchange
with other analysis tools.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.export.exceptions import ExportValidationError, ExportWriteError

logger = logging.getLogger(__name__)


class JSONExporter:
    """
    Export measurement session data to JSON format.
    
    Parameters
    ----------
    output_dir : Path or str
        Directory to write JSON files into.
    indent : int
        Indentation level for JSON pretty-printing.
    ensure_ascii : bool
        If False, non-ASCII characters are preserved (UTF-8).
    """

    def __init__(
        self,
        output_dir: Path | str,
        indent: int = 2,
        ensure_ascii: bool = False,
    ):
        self.output_dir = Path(output_dir)
        self.indent = indent
        self.ensure_ascii = ensure_ascii

    def export_session(
        self,
        session_data: Dict[str, Any],
        output_filename: Optional[str] = None,
    ) -> Path:
        """
        Export a single session to a JSON file.
        
        Parameters
        ----------
        session_data : dict
            Structured session data from HistoryManager.get_session_detail().
        output_filename : str, optional
            Output filename. Auto-generated if None.
        
        Returns
        -------
        Path
            Absolute path to the generated JSON file.
        """
        self._ensure_output_dir()

        session = session_data.get("session", {})
        if not output_filename:
            output_filename = self._make_filename(session.get("name", "export"))

        output_path = self.output_dir / output_filename

        # Build exportable structure
        export_data = {
            "export_metadata": {
                "timestamp": datetime.now().isoformat(),
                "exporter": "Real-Time Object Detection and Measurement System",
                "format_version": "1.0",
            },
            "session": session_data.get("session", {}),
            "calibration": session_data.get("calibration"),
            "measurements": session_data.get("measurements", []),
            "detections": session_data.get("detections", []),
            "reports": session_data.get("reports", []),
            "summary": session_data.get("summary", {}),
        }

        # Write JSON
        try:
            with open(output_path, "w", encoding="utf-8") as fh:
                json.dump(
                    export_data,
                    fh,
                    indent=self.indent,
                    ensure_ascii=self.ensure_ascii,
                )
            logger.info("Exported JSON: %s", output_path)
            return output_path.resolve()

        except (OSError, TypeError) as e:
            raise ExportWriteError(
                f"Cannot write JSON file {output_path}: {e}", cause=e
            ) from e

    def export_multiple_sessions(
        self,
        sessions_data: List[Dict[str, Any]],
        output_filename: Optional[str] = None,
    ) -> Path:
        """
        Export multiple sessions into one JSON file.
        
        Parameters
        ----------
        sessions_data : list[dict]
            List of structured session data dicts.
        output_filename : str, optional
            Output filename.
        
        Returns
        -------
        Path
        """
        self._ensure_output_dir()

        if not output_filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"export_multi_{timestamp}.json"

        output_path = self.output_dir / output_filename

        # Build aggregate structure
        export_data = {
            "export_metadata": {
                "timestamp": datetime.now().isoformat(),
                "exporter": "Real-Time Object Detection and Measurement System",
                "format_version": "1.0",
                "session_count": len(sessions_data),
            },
            "sessions": []
        }

        for sd in sessions_data:
            export_data["sessions"].append({
                "session": sd.get("session", {}),
                "calibration": sd.get("calibration"),
                "measurements": sd.get("measurements", []),
                "detections": sd.get("detections", []),
                "reports": sd.get("reports", []),
                "summary": sd.get("summary", {}),
            })

        # Write JSON
        try:
            with open(output_path, "w", encoding="utf-8") as fh:
                json.dump(
                    export_data,
                    fh,
                    indent=self.indent,
                    ensure_ascii=self.ensure_ascii,
                )
            logger.info("Exported multi-session JSON: %s", output_path)
            return output_path.resolve()

        except (OSError, TypeError) as e:
            raise ExportWriteError(
                f"Cannot write JSON file {output_path}: {e}", cause=e
            ) from e

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ensure_output_dir(self) -> None:
        """Create the output directory if it doesn't exist."""
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ExportValidationError(
                f"Cannot create export directory {self.output_dir}: {e}", cause=e
            ) from e

    def _make_filename(self, session_name: str) -> str:
        """Generate a safe filename from session name and timestamp."""
        safe = "".join(
            c for c in session_name if c.isalnum() or c in ("_", "-")
        )[:40]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{safe}_{timestamp}.json"
