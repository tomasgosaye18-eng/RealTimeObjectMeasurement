"""
export.csv_exporter
-------------------
Export measurement session data to CSV format.

Produces UTF-8 encoded CSV files with clear column headers.
Handles optional fields gracefully (empty string for missing values).

Output files
------------
<session_name>_measurements_<timestamp>.csv
    One row per ObjectMeasurement, with columns for all measurement fields.
<session_name>_detections_<timestamp>.csv
    One row per DetectionRecord, with bounding box and confidence.
<session_name>_summary_<timestamp>.csv
    Single-row session summary.
"""

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.export.exceptions import ExportValidationError, ExportWriteError

logger = logging.getLogger(__name__)


class CSVExporter:
    """
    Export measurement session data to CSV files.
    
    Parameters
    ----------
    output_dir : Path or str
        Directory to write CSV files into.
    encoding : str
        File encoding, default 'utf-8-sig' (adds BOM for Excel compatibility).
    """

    # Column definitions for each CSV type
    MEASUREMENT_COLUMNS = [
        "measurement_id",
        "session_id",
        "object_id",
        "class_name",
        "detection_method",
        "width",
        "height",
        "area",
        "perimeter",
        "length_unit",
        "area_unit",
        "center_x_px",
        "center_y_px",
        "center_x_plane",
        "center_y_plane",
        "measurement_method",
        "measurement_status",
        "detection_confidence",
        "created_at",
    ]

    DETECTION_COLUMNS = [
        "detection_id",
        "session_id",
        "object_id",
        "class_id",
        "class_name",
        "confidence",
        "bbox_x",
        "bbox_y",
        "bbox_width",
        "bbox_height",
        "detection_method",
        "processing_time_ms",
        "created_at",
    ]

    SESSION_COLUMNS = [
        "session_id",
        "name",
        "created_at",
        "source_type",
        "source_path",
        "detection_method",
        "total_objects",
        "measured_count",
        "failed_count",
        "processing_time_ms",
        "status",
        "notes",
        "calibration_name",
        "calibration_method",
        "calibration_unit",
    ]

    def __init__(
        self,
        output_dir: Path | str,
        encoding: str = "utf-8-sig",
    ):
        self.output_dir = Path(output_dir)
        self.encoding = encoding

    def export_session(
        self,
        session_data: Dict[str, Any],
        base_filename: Optional[str] = None,
    ) -> Dict[str, Path]:
        """
        Export a session's data to CSV files.
        
        Generates separate CSV files for session summary, measurements,
        and detection records.
        
        Parameters
        ----------
        session_data : dict
            Structured session data from HistoryManager.get_session_detail().
        base_filename : str, optional
            Base filename prefix. Auto-generated if None.
        
        Returns
        -------
        dict
            {file_type: path} — 'summary', 'measurements', 'detections'
        """
        self._ensure_output_dir()

        session = session_data.get("session", {})
        measurements = session_data.get("measurements", [])
        detections = session_data.get("detections", [])
        calibration = session_data.get("calibration")

        if not base_filename:
            base_filename = self._make_base_filename(session.get("name", "export"))

        # Inject calibration info into session dict for the summary
        session_with_cal = dict(session)
        if calibration:
            session_with_cal["calibration_name"] = calibration.get("name", "")
            session_with_cal["calibration_method"] = calibration.get("method", "")
            session_with_cal["calibration_unit"] = calibration.get("unit", "")
        else:
            session_with_cal["calibration_name"] = ""
            session_with_cal["calibration_method"] = ""
            session_with_cal["calibration_unit"] = ""

        results: Dict[str, Path] = {}

        # 1. Session summary
        summary_path = self.output_dir / f"{base_filename}_summary.csv"
        self._write_csv(
            summary_path,
            self.SESSION_COLUMNS,
            [session_with_cal],
        )
        results["summary"] = summary_path

        # 2. Measurements
        measurements_path = self.output_dir / f"{base_filename}_measurements.csv"
        # Inject session_id into each row
        session_id = session.get("session_id", "")
        enriched_measurements = [
            dict(m, session_id=session_id, measurement_id=m.get("id", ""))
            for m in measurements
        ]
        self._write_csv(
            measurements_path,
            self.MEASUREMENT_COLUMNS,
            enriched_measurements,
        )
        results["measurements"] = measurements_path

        # 3. Detections
        detections_path = self.output_dir / f"{base_filename}_detections.csv"
        enriched_detections = [
            dict(d, session_id=session_id, detection_id=d.get("id", ""))
            for d in detections
        ]
        self._write_csv(
            detections_path,
            self.DETECTION_COLUMNS,
            enriched_detections,
        )
        results["detections"] = detections_path

        logger.info(
            "Exported CSV for session '%s' to %s",
            session.get("name"),
            self.output_dir,
        )
        return results

    def export_multiple_sessions(
        self,
        sessions_data: List[Dict[str, Any]],
        base_filename: Optional[str] = None,
    ) -> Dict[str, Path]:
        """
        Export multiple sessions into combined CSV files.
        
        Parameters
        ----------
        sessions_data : list[dict]
            List of structured session data dicts.
        base_filename : str, optional
            Base filename prefix.
        
        Returns
        -------
        dict
            {file_type: path}
        """
        self._ensure_output_dir()

        if not base_filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"export_multi_{timestamp}"

        all_sessions = []
        all_measurements = []
        all_detections = []

        for session_data in sessions_data:
            session = session_data.get("session", {})
            session_id = session.get("session_id", "")
            calibration = session_data.get("calibration")

            session_row = dict(session)
            if calibration:
                session_row["calibration_name"] = calibration.get("name", "")
                session_row["calibration_method"] = calibration.get("method", "")
                session_row["calibration_unit"] = calibration.get("unit", "")
            else:
                session_row["calibration_name"] = ""
                session_row["calibration_method"] = ""
                session_row["calibration_unit"] = ""
            all_sessions.append(session_row)

            for m in session_data.get("measurements", []):
                all_measurements.append(
                    dict(m, session_id=session_id, measurement_id=m.get("id", ""))
                )
            for d in session_data.get("detections", []):
                all_detections.append(
                    dict(d, session_id=session_id, detection_id=d.get("id", ""))
                )

        results: Dict[str, Path] = {}

        summary_path = self.output_dir / f"{base_filename}_sessions.csv"
        self._write_csv(summary_path, self.SESSION_COLUMNS, all_sessions)
        results["sessions"] = summary_path

        meas_path = self.output_dir / f"{base_filename}_measurements.csv"
        self._write_csv(meas_path, self.MEASUREMENT_COLUMNS, all_measurements)
        results["measurements"] = meas_path

        det_path = self.output_dir / f"{base_filename}_detections.csv"
        self._write_csv(det_path, self.DETECTION_COLUMNS, all_detections)
        results["detections"] = det_path

        logger.info(
            "Exported %d sessions to combined CSV files in %s",
            len(sessions_data),
            self.output_dir,
        )
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _write_csv(
        self,
        path: Path,
        columns: List[str],
        rows: List[Dict[str, Any]],
    ) -> None:
        """Write rows to a CSV file with the specified column order."""
        try:
            with open(path, "w", newline="", encoding=self.encoding) as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=columns,
                    extrasaction="ignore",
                    restval="",        # Empty string for missing optional fields
                )
                writer.writeheader()
                writer.writerows(rows)

            logger.debug("Wrote CSV: %s (%d rows)", path, len(rows))

        except OSError as e:
            raise ExportWriteError(
                f"Cannot write CSV file {path}: {e}", cause=e
            ) from e

    def _ensure_output_dir(self) -> None:
        """Create the output directory if it doesn't exist."""
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ExportValidationError(
                f"Cannot create export directory {self.output_dir}: {e}", cause=e
            ) from e

    def _make_base_filename(self, session_name: str) -> str:
        """Generate a safe base filename from session name and timestamp."""
        safe_name = "".join(
            c for c in session_name if c.isalnum() or c in ("_", "-")
        )[:40]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{safe_name}_{timestamp}"
