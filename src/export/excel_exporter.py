"""
export.excel_exporter
---------------------
Export measurement session data to Excel XLSX format using OpenPyXL.

Produces professional workbooks with multiple sheets, styled headers,
appropriate column widths, frozen header rows, and autofilters.

Sheets
------
Session Summary     — session-level metadata and counts
Object Measurements — one row per measured object
Detection Records   — one row per raw detection
Calibration Info    — calibration profile details
Statistics          — computed statistical summary
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openpyxl import Workbook
from openpyxl.styles import (
    Alignment, Border, Font, GradientFill, PatternFill,
    Side,
)
from openpyxl.utils import get_column_letter

from src.export.exceptions import ExportValidationError, ExportWriteError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------

HEADER_FILL = PatternFill(
    start_color="1A237E", end_color="1A237E", fill_type="solid"
)
HEADER_FONT = Font(
    name="Calibri", bold=True, color="FFFFFF", size=10
)
SUBHEADER_FILL = PatternFill(
    start_color="E8EAF6", end_color="E8EAF6", fill_type="solid"
)
SUBHEADER_FONT = Font(
    name="Calibri", bold=True, color="1A237E", size=10
)
BODY_FONT = Font(name="Calibri", size=10)
ALT_FILL = PatternFill(
    start_color="F5F5F5", end_color="F5F5F5", fill_type="solid"
)
BORDER_SIDE = Side(style="thin", color="9FA8DA")
THIN_BORDER = Border(
    left=BORDER_SIDE, right=BORDER_SIDE,
    top=BORDER_SIDE, bottom=BORDER_SIDE,
)
CENTER_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT_ALIGN = Alignment(horizontal="left", vertical="center", wrap_text=True)


class ExcelExporter:
    """
    Export measurement session data to Excel XLSX workbooks.
    
    Parameters
    ----------
    output_dir : Path or str
        Directory to write XLSX files into.
    """

    def __init__(self, output_dir: Path | str):
        self.output_dir = Path(output_dir)

    def export_session(
        self,
        session_data: Dict[str, Any],
        output_filename: Optional[str] = None,
    ) -> Path:
        """
        Export a single session to an Excel workbook.
        
        Parameters
        ----------
        session_data : dict
            Structured session data from HistoryManager.get_session_detail().
        output_filename : str, optional
            Output filename. Auto-generated if None.
        
        Returns
        -------
        Path
            Absolute path to the generated XLSX file.
        """
        self._ensure_output_dir()

        session = session_data.get("session", {})
        if not output_filename:
            output_filename = self._make_filename(session.get("name", "export"))

        output_path = self.output_dir / output_filename

        wb = Workbook()
        # Remove default sheet
        if "Sheet" in wb.sheetnames:
            del wb["Sheet"]

        # Build each sheet
        self._build_session_summary_sheet(wb, session_data)
        self._build_measurements_sheet(wb, session_data)
        self._build_detections_sheet(wb, session_data)
        self._build_calibration_sheet(wb, session_data)
        self._build_statistics_sheet(wb, session_data)

        try:
            wb.save(str(output_path))
            logger.info("Exported Excel workbook: %s", output_path)
            return output_path.resolve()
        except OSError as e:
            raise ExportWriteError(
                f"Cannot save Excel file {output_path}: {e}", cause=e
            ) from e

    def export_multiple_sessions(
        self,
        sessions_data: List[Dict[str, Any]],
        output_filename: Optional[str] = None,
    ) -> Path:
        """
        Export multiple sessions into one Excel workbook.
        
        Aggregates all session data into combined sheets with a session
        identifier column for reference.
        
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
            output_filename = f"export_multi_{timestamp}.xlsx"

        output_path = self.output_dir / output_filename

        wb = Workbook()
        if "Sheet" in wb.sheetnames:
            del wb["Sheet"]

        # Combined sessions overview
        self._build_multi_sessions_sheet(wb, sessions_data)

        # Combined measurements
        self._build_multi_measurements_sheet(wb, sessions_data)

        # Combined detections
        self._build_multi_detections_sheet(wb, sessions_data)

        try:
            wb.save(str(output_path))
            logger.info(
                "Exported multi-session Excel workbook: %s", output_path
            )
            return output_path.resolve()
        except OSError as e:
            raise ExportWriteError(
                f"Cannot save Excel file {output_path}: {e}", cause=e
            ) from e

    # ------------------------------------------------------------------
    # Single-session sheets
    # ------------------------------------------------------------------

    def _build_session_summary_sheet(
        self, wb: Workbook, session_data: Dict[str, Any]
    ) -> None:
        """Build the Session Summary sheet."""
        ws = wb.create_sheet("Session Summary")
        session = session_data.get("session", {})
        calibration = session_data.get("calibration")

        headers = [
            "Session ID", "Name", "Created At", "Source Type", "Source Path",
            "Detection Method", "Total Objects", "Measured Count",
            "Failed Count", "Processing Time (ms)", "Status", "Notes",
            "Calibration Name", "Calibration Method", "Calibration Unit",
        ]

        # Build value row
        values = [
            session.get("session_id", ""),
            session.get("name", ""),
            session.get("created_at", ""),
            session.get("source_type", ""),
            session.get("source_path", "") or "",
            session.get("detection_method", ""),
            session.get("total_objects", 0),
            session.get("measured_count", 0),
            session.get("failed_count", 0),
            session.get("processing_time_ms") or "",
            session.get("status", ""),
            session.get("notes", "") or "",
            calibration.get("name", "") if calibration else "",
            calibration.get("method", "") if calibration else "",
            calibration.get("unit", "") if calibration else "",
        ]

        self._write_header_row(ws, headers, row=1)
        self._write_data_row(ws, values, row=2, alternate=False)
        self._auto_column_widths(ws)
        ws.freeze_panes = "A2"

    def _build_measurements_sheet(
        self, wb: Workbook, session_data: Dict[str, Any]
    ) -> None:
        """Build the Object Measurements sheet."""
        ws = wb.create_sheet("Object Measurements")

        headers = [
            "Object ID", "Class Name", "Detection Method",
            "Width", "Height", "Area", "Perimeter",
            "Length Unit", "Area Unit",
            "Center X (px)", "Center Y (px)",
            "Center X (plane)", "Center Y (plane)",
            "Measurement Method", "Status", "Confidence", "Created At",
        ]

        self._write_header_row(ws, headers, row=1)
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}1"
        ws.freeze_panes = "A2"

        measurements = session_data.get("measurements", [])
        for idx, m in enumerate(measurements, start=2):
            alternate = (idx % 2 == 0)
            values = [
                m.get("object_id", ""),
                m.get("class_name", "") or "",
                m.get("detection_method", ""),
                self._fmt_num(m.get("width")),
                self._fmt_num(m.get("height")),
                self._fmt_num(m.get("area")),
                self._fmt_num(m.get("perimeter")),
                m.get("length_unit", ""),
                m.get("area_unit", ""),
                self._fmt_num(m.get("center_x_px")),
                self._fmt_num(m.get("center_y_px")),
                self._fmt_num(m.get("center_x_plane")),
                self._fmt_num(m.get("center_y_plane")),
                m.get("measurement_method", ""),
                m.get("measurement_status", ""),
                self._fmt_num(m.get("detection_confidence")),
                m.get("created_at", ""),
            ]
            self._write_data_row(ws, values, row=idx, alternate=alternate)

        self._auto_column_widths(ws)

    def _build_detections_sheet(
        self, wb: Workbook, session_data: Dict[str, Any]
    ) -> None:
        """Build the Detection Records sheet."""
        ws = wb.create_sheet("Detection Records")

        headers = [
            "Object ID", "Class ID", "Class Name", "Confidence",
            "BBox X", "BBox Y", "BBox Width", "BBox Height",
            "Detection Method", "Processing Time (ms)", "Created At",
        ]

        self._write_header_row(ws, headers, row=1)
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}1"
        ws.freeze_panes = "A2"

        detections = session_data.get("detections", [])
        for idx, d in enumerate(detections, start=2):
            alternate = (idx % 2 == 0)
            values = [
                d.get("object_id", ""),
                d.get("class_id", "") if d.get("class_id") is not None else "",
                d.get("class_name", "") or "",
                self._fmt_num(d.get("confidence")),
                d.get("bbox_x", ""),
                d.get("bbox_y", ""),
                d.get("bbox_width", ""),
                d.get("bbox_height", ""),
                d.get("detection_method", ""),
                self._fmt_num(d.get("processing_time_ms")),
                d.get("created_at", ""),
            ]
            self._write_data_row(ws, values, row=idx, alternate=alternate)

        self._auto_column_widths(ws)

    def _build_calibration_sheet(
        self, wb: Workbook, session_data: Dict[str, Any]
    ) -> None:
        """Build the Calibration Information sheet."""
        ws = wb.create_sheet("Calibration Info")

        headers = [
            "Profile ID", "Name", "Method", "Unit",
            "Pixels Per Unit", "Status", "Created At",
        ]
        self._write_header_row(ws, headers, row=1)
        ws.freeze_panes = "A2"

        calibration = session_data.get("calibration")
        if calibration:
            values = [
                calibration.get("profile_id", ""),
                calibration.get("name", ""),
                calibration.get("method", ""),
                calibration.get("unit", ""),
                self._fmt_num(calibration.get("pixels_per_unit")),
                calibration.get("calibration_status", ""),
                calibration.get("created_at", ""),
            ]
            self._write_data_row(ws, values, row=2, alternate=False)
        else:
            ws.cell(row=2, column=1, value="No calibration profile used for this session.")
            ws.cell(row=2, column=1).font = Font(italic=True, color="9E9E9E")

        self._auto_column_widths(ws)

    def _build_statistics_sheet(
        self, wb: Workbook, session_data: Dict[str, Any]
    ) -> None:
        """Build the Statistics sheet."""
        ws = wb.create_sheet("Statistics")
        measurements = session_data.get("measurements", [])
        session = session_data.get("session", {})

        successful = [
            m for m in measurements
            if m.get("measurement_status") in ["success", "partial"]
            and m.get("width") is not None
            and m.get("height") is not None
            and m.get("area") is not None
        ]

        # Header
        ws["A1"] = "Statistical Summary"
        ws["A1"].font = Font(bold=True, size=12, color="1A237E")
        ws["A1"].alignment = LEFT_ALIGN

        # Metric table
        metrics: List[Tuple[str, Any]] = [
            ("Total Objects Detected", session.get("total_objects", 0)),
            ("Successfully Measured", session.get("measured_count", 0)),
            ("Failed Measurements", session.get("failed_count", 0)),
            ("Measurements Used for Stats", len(successful)),
        ]

        if successful:
            widths = [m["width"] for m in successful]
            heights = [m["height"] for m in successful]
            areas = [m["area"] for m in successful]
            unit = successful[0].get("length_unit", "")
            area_unit = successful[0].get("area_unit", "")

            metrics.extend([
                (f"Average Width ({unit})", round(sum(widths) / len(widths), 4)),
                (f"Average Height ({unit})", round(sum(heights) / len(heights), 4)),
                (f"Average Area ({area_unit})", round(sum(areas) / len(areas), 4)),
                (f"Minimum Area ({area_unit})", round(min(areas), 4)),
                (f"Maximum Area ({area_unit})", round(max(areas), 4)),
                (f"Width Range ({unit})", round(max(widths) - min(widths), 4)),
                (f"Height Range ({unit})", round(max(heights) - min(heights), 4)),
            ])

        # Write metric / value headers
        self._write_header_row(ws, ["Metric", "Value"], row=3)
        ws.freeze_panes = "A4"

        for row_idx, (metric, value) in enumerate(metrics, start=4):
            alternate = (row_idx % 2 == 0)
            self._write_data_row(ws, [metric, value], row=row_idx, alternate=alternate)

        self._auto_column_widths(ws)

    # ------------------------------------------------------------------
    # Multi-session sheets
    # ------------------------------------------------------------------

    def _build_multi_sessions_sheet(
        self, wb: Workbook, sessions_data: List[Dict[str, Any]]
    ) -> None:
        """Build a combined sessions overview sheet."""
        ws = wb.create_sheet("Sessions")
        headers = [
            "Session ID", "Name", "Created At", "Source Type",
            "Detection Method", "Total Objects", "Measured Count",
            "Failed Count", "Status", "Calibration Name",
        ]
        self._write_header_row(ws, headers, row=1)
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}1"
        ws.freeze_panes = "A2"

        for idx, sd in enumerate(sessions_data, start=2):
            session = sd.get("session", {})
            calibration = sd.get("calibration")
            alternate = (idx % 2 == 0)
            values = [
                session.get("session_id", ""),
                session.get("name", ""),
                session.get("created_at", ""),
                session.get("source_type", ""),
                session.get("detection_method", ""),
                session.get("total_objects", 0),
                session.get("measured_count", 0),
                session.get("failed_count", 0),
                session.get("status", ""),
                calibration.get("name", "") if calibration else "",
            ]
            self._write_data_row(ws, values, row=idx, alternate=alternate)

        self._auto_column_widths(ws)

    def _build_multi_measurements_sheet(
        self, wb: Workbook, sessions_data: List[Dict[str, Any]]
    ) -> None:
        """Build a combined measurements sheet across all sessions."""
        ws = wb.create_sheet("All Measurements")
        headers = [
            "Session ID", "Session Name", "Object ID", "Class Name",
            "Detection Method", "Width", "Height", "Area", "Perimeter",
            "Length Unit", "Area Unit", "Status", "Confidence",
        ]
        self._write_header_row(ws, headers, row=1)
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}1"
        ws.freeze_panes = "A2"

        row_idx = 2
        for sd in sessions_data:
            session = sd.get("session", {})
            session_id = session.get("session_id", "")
            session_name = session.get("name", "")
            for m in sd.get("measurements", []):
                alternate = (row_idx % 2 == 0)
                values = [
                    session_id, session_name,
                    m.get("object_id", ""),
                    m.get("class_name", "") or "",
                    m.get("detection_method", ""),
                    self._fmt_num(m.get("width")),
                    self._fmt_num(m.get("height")),
                    self._fmt_num(m.get("area")),
                    self._fmt_num(m.get("perimeter")),
                    m.get("length_unit", ""),
                    m.get("area_unit", ""),
                    m.get("measurement_status", ""),
                    self._fmt_num(m.get("detection_confidence")),
                ]
                self._write_data_row(ws, values, row=row_idx, alternate=alternate)
                row_idx += 1

        self._auto_column_widths(ws)

    def _build_multi_detections_sheet(
        self, wb: Workbook, sessions_data: List[Dict[str, Any]]
    ) -> None:
        """Build a combined detections sheet across all sessions."""
        ws = wb.create_sheet("All Detections")
        headers = [
            "Session ID", "Object ID", "Class Name", "Confidence",
            "BBox X", "BBox Y", "BBox Width", "BBox Height",
            "Detection Method",
        ]
        self._write_header_row(ws, headers, row=1)
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}1"
        ws.freeze_panes = "A2"

        row_idx = 2
        for sd in sessions_data:
            session_id = sd.get("session", {}).get("session_id", "")
            for d in sd.get("detections", []):
                alternate = (row_idx % 2 == 0)
                values = [
                    session_id,
                    d.get("object_id", ""),
                    d.get("class_name", "") or "",
                    self._fmt_num(d.get("confidence")),
                    d.get("bbox_x", ""),
                    d.get("bbox_y", ""),
                    d.get("bbox_width", ""),
                    d.get("bbox_height", ""),
                    d.get("detection_method", ""),
                ]
                self._write_data_row(ws, values, row=row_idx, alternate=alternate)
                row_idx += 1

        self._auto_column_widths(ws)

    # ------------------------------------------------------------------
    # Style helpers
    # ------------------------------------------------------------------

    def _write_header_row(
        self, ws, headers: List[str], row: int = 1
    ) -> None:
        """Write a styled header row."""
        for col_idx, header in enumerate(headers, start=1):
            cell = ws.cell(row=row, column=col_idx, value=header)
            cell.font = HEADER_FONT
            cell.fill = HEADER_FILL
            cell.alignment = CENTER_ALIGN
            cell.border = THIN_BORDER
        ws.row_dimensions[row].height = 20

    def _write_data_row(
        self,
        ws,
        values: List[Any],
        row: int,
        alternate: bool = False,
    ) -> None:
        """Write a styled data row with optional alternating fill."""
        fill = ALT_FILL if alternate else None
        for col_idx, value in enumerate(values, start=1):
            cell = ws.cell(row=row, column=col_idx, value=value)
            cell.font = BODY_FONT
            cell.alignment = LEFT_ALIGN
            cell.border = THIN_BORDER
            if fill:
                cell.fill = fill
        ws.row_dimensions[row].height = 16

    def _auto_column_widths(self, ws, min_width: int = 8, max_width: int = 50) -> None:
        """Set column widths based on the maximum content length."""
        for col in ws.columns:
            max_len = 0
            col_letter = get_column_letter(col[0].column)
            for cell in col:
                if cell.value:
                    max_len = max(max_len, len(str(cell.value)))
            adjusted = min(max(min_width, max_len + 2), max_width)
            ws.column_dimensions[col_letter].width = adjusted

    def _fmt_num(self, value) -> Any:
        """Return a numeric value rounded to 4 decimal places, or empty string."""
        if value is None:
            return ""
        try:
            return round(float(value), 4)
        except (TypeError, ValueError):
            return ""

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
        return f"{safe}_{timestamp}.xlsx"
