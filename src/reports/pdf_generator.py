"""
reports.pdf_generator
---------------------
Professional PDF report generation using ReportLab.

PDFGenerator creates multi-page PDF reports containing:
- Report header with session metadata
- Session information table
- Measurement results table (paginated)
- Statistical summary
- Optional images
- Footer with page numbers
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, LETTER, LEGAL, landscape, portrait
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, Image,
    PageBreak, KeepTogether,
)
from reportlab.platypus.flowables import HRFlowable

from src.reports.report_config import ReportConfig
from src.reports.report_template import (
    ReportColors, build_styles, get_measurement_table_style,
    apply_alternating_rows, get_session_info_table_style,
)

logger = logging.getLogger(__name__)


class PDFGenerator:
    """
    Generate professional PDF reports for measurement sessions.
    
    Parameters
    ----------
    config : ReportConfig
        Report configuration.
    """

    def __init__(self, config: Optional[ReportConfig] = None):
        self.config = config or ReportConfig()
        self.styles = build_styles()

    def generate(
        self,
        session_data: Dict[str, Any],
        output_path: Path | str,
    ) -> Path:
        """
        Generate a PDF report from session data.
        
        Parameters
        ----------
        session_data : dict
            Structured session data from HistoryManager.get_session_detail().
            Expected keys: session, measurements, detections, calibration, summary.
        output_path : Path or str
            Destination file path for the PDF.
        
        Returns
        -------
        Path
            Absolute path to the generated PDF file.
        
        Raises
        ------
        FileNotFoundError
            If required session data is missing.
        IOError
            If the PDF cannot be written.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build document
        page_size = self._get_page_size()
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=page_size,
            rightMargin=1.5 * cm,
            leftMargin=1.5 * cm,
            topMargin=2.0 * cm,
            bottomMargin=2.0 * cm,
            title=self.config.title,
            author=self.config.author,
            subject=self.config.subject,
        )

        # Build story (content)
        story = []

        # 1. Report header
        story.extend(self._build_header(session_data))

        # 2. Session information
        story.extend(self._build_session_info(session_data))

        # 3. Measurement results table
        story.extend(self._build_measurements_table(session_data))

        # 4. Statistical summary
        if self.config.include_statistics:
            story.extend(self._build_statistics(session_data))

        # 5. Footer note
        story.extend(self._build_footer_note())

        # Build the PDF
        try:
            doc.build(
                story,
                onFirstPage=self._add_page_number,
                onLaterPages=self._add_page_number,
            )
            logger.info("Generated PDF report: %s", output_path)
            return output_path.resolve()
        except Exception as e:
            logger.error("Failed to generate PDF: %s", e)
            raise IOError(f"PDF generation failed: {e}") from e

    def _get_page_size(self):
        """Return the configured page size tuple."""
        size_map = {
            "A4": A4,
            "Letter": LETTER,
            "Legal": LEGAL,
        }
        base_size = size_map.get(self.config.page_size, A4)

        if self.config.orientation == "landscape":
            return landscape(base_size)
        else:
            return portrait(base_size)

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------

    def _build_header(self, session_data: Dict[str, Any]) -> List:
        """Build the report header section."""
        elements = []

        session = session_data.get("session", {})
        session_name = session.get("name", "Unnamed Session")

        # Title box with colored background
        title_table = Table(
            [[Paragraph(self.config.title, self.styles["ReportTitle"])]],
            colWidths=["100%"],
        )
        title_table.setStyle([
            ("BACKGROUND", (0, 0), (-1, -1), ReportColors.BG_HEADER),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ])
        elements.append(title_table)
        elements.append(Spacer(1, 0.3 * cm))

        # Session name as subtitle
        subtitle = Paragraph(
            f"<b>Session:</b> {session_name}",
            self.styles["BodyText"]
        )
        elements.append(subtitle)

        # Generation timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        gen_time = Paragraph(
            f"<i>Generated: {timestamp}</i>",
            self.styles["BodyTextSmall"]
        )
        elements.append(gen_time)
        elements.append(Spacer(1, 0.5 * cm))

        return elements

    # ------------------------------------------------------------------
    # Session Information
    # ------------------------------------------------------------------

    def _build_session_info(self, session_data: Dict[str, Any]) -> List:
        """Build the session information section."""
        elements = []

        session = session_data.get("session", {})
        calibration = session_data.get("calibration")
        summary = session_data.get("summary", {})

        elements.append(Paragraph("Session Information", self.styles["SectionHeader"]))

        # Build info rows
        rows = []

        # Session ID
        session_id = session.get("session_id", "N/A")
        rows.append(["Session ID:", session_id])

        # Created at
        created_str = session.get("created_at", "N/A")
        if created_str != "N/A":
            try:
                created_dt = datetime.fromisoformat(created_str)
                created_str = created_dt.strftime("%Y-%m-%d %H:%M:%S")
            except:
                pass
        rows.append(["Created:", created_str])

        # Source type and path
        source_type = session.get("source_type", "unknown")
        rows.append(["Source Type:", source_type.capitalize()])

        source_path = session.get("source_path")
        if source_path:
            # Truncate long paths
            if len(source_path) > 60:
                source_path = "..." + source_path[-57:]
            rows.append(["Source Path:", source_path])

        # Detection method
        detection_method = session.get("detection_method", "unknown")
        rows.append(["Detection Method:", detection_method.upper()])

        # Calibration
        if calibration:
            cal_name = calibration.get("name", "N/A")
            cal_method = calibration.get("method", "N/A")
            cal_unit = calibration.get("unit", "N/A")
            rows.append(["Calibration:", f"{cal_name} ({cal_method}, {cal_unit})"])
        else:
            rows.append(["Calibration:", "None"])

        # Object counts
        total_objects = session.get("total_objects", 0)
        measured_count = session.get("measured_count", 0)
        failed_count = session.get("failed_count", 0)
        rows.append(["Total Objects:", str(total_objects)])
        rows.append(["Measured Successfully:", str(measured_count)])
        rows.append(["Failed Measurements:", str(failed_count)])

        # Processing time
        proc_time = session.get("processing_time_ms")
        if proc_time is not None:
            rows.append(["Processing Time:", f"{proc_time:.2f} ms"])

        # Status
        status = session.get("status", "unknown")
        rows.append(["Session Status:", status.capitalize()])

        # Build table
        info_table = Table(rows, colWidths=[4 * cm, None])
        info_table.setStyle(get_session_info_table_style())
        elements.append(info_table)
        elements.append(Spacer(1, 0.5 * cm))

        return elements

    # ------------------------------------------------------------------
    # Measurements Table
    # ------------------------------------------------------------------

    def _build_measurements_table(self, session_data: Dict[str, Any]) -> List:
        """Build the measurement results table."""
        elements = []

        measurements = session_data.get("measurements", [])

        if not measurements:
            elements.append(Paragraph(
                "Measurement Results",
                self.styles["SectionHeader"]
            ))
            elements.append(Paragraph(
                "<i>No measurements recorded for this session.</i>",
                self.styles["NoteText"]
            ))
            elements.append(Spacer(1, 0.5 * cm))
            return elements

        elements.append(Paragraph(
            "Measurement Results",
            self.styles["SectionHeader"]
        ))

        # Build table header
        header = [
            "Object ID",
            "Class",
            "Width",
            "Height",
            "Area",
            "Perimeter",
            "Unit",
            "Status",
        ]

        # Build data rows
        data_rows = [header]
        for m in measurements:
            obj_id = str(m.get("object_id", "N/A"))
            class_name = m.get("class_name") or "-"

            # Format measurements
            width = m.get("width")
            height = m.get("height")
            area = m.get("area")
            perimeter = m.get("perimeter")

            width_str = f"{width:.2f}" if width is not None else "-"
            height_str = f"{height:.2f}" if height is not None else "-"
            area_str = f"{area:.2f}" if area is not None else "-"
            perim_str = f"{perimeter:.2f}" if perimeter is not None else "-"

            unit = m.get("length_unit", "")
            status = m.get("measurement_status", "unknown")

            row = [
                obj_id,
                class_name,
                width_str,
                height_str,
                area_str,
                perim_str,
                unit,
                status,
            ]
            data_rows.append(row)

        # Create table
        col_widths = [1.5*cm, 2.5*cm, 1.8*cm, 1.8*cm, 2.0*cm, 2.0*cm, 1.2*cm, 2.0*cm]
        table = Table(data_rows, colWidths=col_widths, repeatRows=1)

        # Apply style with alternating rows
        base_style = get_measurement_table_style()
        full_style = apply_alternating_rows(base_style, len(measurements))
        table.setStyle(full_style)

        elements.append(table)
        elements.append(Spacer(1, 0.5 * cm))

        return elements

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def _build_statistics(self, session_data: Dict[str, Any]) -> List:
        """Build the statistical summary section."""
        elements = []

        measurements = session_data.get("measurements", [])
        session = session_data.get("session", {})

        elements.append(Paragraph(
            "Statistical Summary",
            self.styles["SectionHeader"]
        ))

        # Filter successful measurements
        successful = [
            m for m in measurements
            if m.get("measurement_status") in ["success", "partial"]
            and m.get("width") is not None
            and m.get("height") is not None
            and m.get("area") is not None
        ]

        if not successful:
            elements.append(Paragraph(
                "<i>No successful measurements available for statistics.</i>",
                self.styles["NoteText"]
            ))
            elements.append(Spacer(1, 0.5 * cm))
            return elements

        # Compute statistics
        widths = [m["width"] for m in successful]
        heights = [m["height"] for m in successful]
        areas = [m["area"] for m in successful]

        avg_width = sum(widths) / len(widths)
        avg_height = sum(heights) / len(heights)
        avg_area = sum(areas) / len(areas)
        min_area = min(areas)
        max_area = max(areas)

        unit = successful[0].get("length_unit", "")
        area_unit = successful[0].get("area_unit", "")

        # Build stats table
        rows = [
            ["Metric", "Value"],
            ["Successful Measurements", f"{len(successful)}"],
            ["Average Width", f"{avg_width:.2f} {unit}"],
            ["Average Height", f"{avg_height:.2f} {unit}"],
            ["Average Area", f"{avg_area:.2f} {area_unit}"],
            ["Minimum Area", f"{min_area:.2f} {area_unit}"],
            ["Maximum Area", f"{max_area:.2f} {area_unit}"],
        ]

        stats_table = Table(rows, colWidths=[5 * cm, None])
        stats_table.setStyle(get_session_info_table_style())
        elements.append(stats_table)
        elements.append(Spacer(1, 0.5 * cm))

        return elements

    # ------------------------------------------------------------------
    # Footer
    # ------------------------------------------------------------------

    def _build_footer_note(self) -> List:
        """Build the footer note section."""
        elements = []
        elements.append(HRFlowable(
            width="100%",
            thickness=0.5,
            color=ReportColors.LINE_THIN,
            spaceBefore=0.5 * cm,
            spaceAfter=0.3 * cm,
        ))
        elements.append(Paragraph(
            "<i>This report was generated automatically by the Real-Time Object "
            "Detection and Measurement System. Measurements are based on the "
            "configured calibration profile and detection method. For critical "
            "applications, verify results independently.</i>",
            self.styles["NoteText"]
        ))
        return elements

    def _add_page_number(self, canvas, doc):
        """Add page number to the footer (called by ReportLab)."""
        canvas.saveState()
        page_num = canvas.getPageNumber()
        text = f"Page {page_num}"
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(ReportColors.TEXT_LIGHT)
        canvas.drawRightString(
            doc.width + doc.leftMargin,
            0.75 * cm,
            text
        )
        canvas.restoreState()
