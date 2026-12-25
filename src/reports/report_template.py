"""
reports.report_template
-----------------------
ReportLab styles, colors, and reusable layout elements for PDF reports.

Centralizes all visual styling so PDFGenerator can remain
focused on structure and data population.
"""

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT


# ---------------------------------------------------------------------------
# Color Palette
# ---------------------------------------------------------------------------

class ReportColors:
    """Consistent color palette for report elements."""

    # Primary brand color
    PRIMARY       = colors.HexColor("#1a237e")     # Dark indigo
    SECONDARY     = colors.HexColor("#283593")     # Slightly lighter indigo
    ACCENT        = colors.HexColor("#3949ab")     # Accent indigo

    # Table colors
    TABLE_HEADER  = colors.HexColor("#e8eaf6")     # Light indigo background
    TABLE_ROW_ALT = colors.HexColor("#f5f5f5")     # Light grey for alternating rows
    TABLE_BORDER  = colors.HexColor("#9fa8da")     # Soft indigo border
    TABLE_GRID    = colors.HexColor("#c5cae9")     # Very light indigo grid

    # Status indicator colors
    STATUS_OK     = colors.HexColor("#2e7d32")     # Dark green
    STATUS_WARN   = colors.HexColor("#e65100")     # Dark orange
    STATUS_FAIL   = colors.HexColor("#b71c1c")     # Dark red

    # Text colors
    TEXT_DARK     = colors.HexColor("#212121")     # Near-black body text
    TEXT_MED      = colors.HexColor("#616161")     # Medium grey subtext
    TEXT_LIGHT    = colors.HexColor("#9e9e9e")     # Light grey notes

    # Background
    BG_HEADER     = colors.HexColor("#1a237e")     # Page header stripe
    BG_SECTION    = colors.HexColor("#e8eaf6")     # Section header background
    BG_STAT_BOX   = colors.HexColor("#f3f4ff")     # Stat box fill

    # Lines
    LINE_THIN     = colors.HexColor("#9fa8da")
    LINE_THICK    = colors.HexColor("#1a237e")


# ---------------------------------------------------------------------------
# Style Sheet
# ---------------------------------------------------------------------------

def build_styles() -> dict:
    """
    Build and return all named paragraph styles for the report.
    
    Returns
    -------
    dict
        {style_name: ParagraphStyle}
    """
    base = getSampleStyleSheet()

    styles = {}

    # ---- Header ----
    styles["ReportTitle"] = ParagraphStyle(
        name="ReportTitle",
        parent=base["Title"],
        fontSize=22,
        leading=28,
        textColor=colors.white,
        alignment=TA_CENTER,
        spaceAfter=4,
    )

    styles["ReportSubtitle"] = ParagraphStyle(
        name="ReportSubtitle",
        parent=base["Normal"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#c5cae9"),
        alignment=TA_CENTER,
        spaceAfter=2,
    )

    # ---- Section headers ----
    styles["SectionHeader"] = ParagraphStyle(
        name="SectionHeader",
        parent=base["Heading2"],
        fontSize=13,
        leading=16,
        textColor=ReportColors.PRIMARY,
        spaceBefore=14,
        spaceAfter=6,
        borderPad=4,
    )

    styles["SubsectionHeader"] = ParagraphStyle(
        name="SubsectionHeader",
        parent=base["Heading3"],
        fontSize=11,
        leading=14,
        textColor=ReportColors.SECONDARY,
        spaceBefore=8,
        spaceAfter=4,
    )

    # ---- Body text ----
    styles["BodyText"] = ParagraphStyle(
        name="BodyText",
        parent=base["Normal"],
        fontSize=9,
        leading=12,
        textColor=ReportColors.TEXT_DARK,
        spaceAfter=4,
    )

    styles["BodyTextSmall"] = ParagraphStyle(
        name="BodyTextSmall",
        parent=base["Normal"],
        fontSize=8,
        leading=11,
        textColor=ReportColors.TEXT_MED,
        spaceAfter=2,
    )

    styles["NoteText"] = ParagraphStyle(
        name="NoteText",
        parent=base["Normal"],
        fontSize=8,
        leading=11,
        textColor=ReportColors.TEXT_LIGHT,
        spaceBefore=4,
        spaceAfter=4,
    )

    # ---- Table cells ----
    styles["TableHeader"] = ParagraphStyle(
        name="TableHeader",
        parent=base["Normal"],
        fontSize=8,
        leading=10,
        textColor=ReportColors.PRIMARY,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    )

    styles["TableCell"] = ParagraphStyle(
        name="TableCell",
        parent=base["Normal"],
        fontSize=8,
        leading=10,
        textColor=ReportColors.TEXT_DARK,
        alignment=TA_CENTER,
    )

    styles["TableCellLeft"] = ParagraphStyle(
        name="TableCellLeft",
        parent=base["Normal"],
        fontSize=8,
        leading=10,
        textColor=ReportColors.TEXT_DARK,
        alignment=TA_LEFT,
    )

    # ---- Statistics ----
    styles["StatLabel"] = ParagraphStyle(
        name="StatLabel",
        parent=base["Normal"],
        fontSize=8,
        leading=10,
        textColor=ReportColors.TEXT_MED,
        alignment=TA_CENTER,
    )

    styles["StatValue"] = ParagraphStyle(
        name="StatValue",
        parent=base["Normal"],
        fontSize=14,
        leading=18,
        textColor=ReportColors.PRIMARY,
        alignment=TA_CENTER,
        fontName="Helvetica-Bold",
    )

    # ---- Footer ----
    styles["Footer"] = ParagraphStyle(
        name="Footer",
        parent=base["Normal"],
        fontSize=8,
        leading=10,
        textColor=ReportColors.TEXT_LIGHT,
        alignment=TA_CENTER,
    )

    styles["FooterRight"] = ParagraphStyle(
        name="FooterRight",
        parent=base["Normal"],
        fontSize=8,
        leading=10,
        textColor=ReportColors.TEXT_LIGHT,
        alignment=TA_RIGHT,
    )

    return styles


# ---------------------------------------------------------------------------
# Table Styles
# ---------------------------------------------------------------------------

from reportlab.platypus import TableStyle


def get_measurement_table_style() -> TableStyle:
    """Return the standard table style for the measurement results table."""
    return TableStyle([
        # Header row
        ("BACKGROUND",    (0, 0), (-1, 0), ReportColors.TABLE_HEADER),
        ("TEXTCOLOR",     (0, 0), (-1, 0), ReportColors.PRIMARY),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0), 8),
        ("ALIGN",         (0, 0), (-1, 0), "CENTER"),
        ("TOPPADDING",    (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),

        # Data rows
        ("FONTNAME",      (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 1), (-1, -1), 8),
        ("ALIGN",         (0, 1), (-1, -1), "CENTER"),
        ("TOPPADDING",    (0, 1), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),

        # Alternating row colors (applied dynamically)
        # Grid
        ("GRID",          (0, 0), (-1, -1), 0.4, ReportColors.TABLE_GRID),
        ("LINEBELOW",     (0, 0), (-1, 0), 1.0, ReportColors.TABLE_BORDER),

        # Rounded corners (simulate with box)
        ("BOX",           (0, 0), (-1, -1), 0.5, ReportColors.TABLE_BORDER),

        # Vertical align
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ])


def apply_alternating_rows(
    table_style: TableStyle,
    num_data_rows: int,
) -> TableStyle:
    """
    Add alternating grey background to data rows.
    
    Parameters
    ----------
    table_style : TableStyle
        Base style to extend.
    num_data_rows : int
        Number of data rows (not counting the header).
    
    Returns
    -------
    TableStyle
        Extended table style with alternating backgrounds.
    """
    commands = list(table_style._cmds)
    for row_idx in range(1, num_data_rows + 1):
        if row_idx % 2 == 0:
            commands.append((
                "BACKGROUND",
                (0, row_idx),
                (-1, row_idx),
                ReportColors.TABLE_ROW_ALT,
            ))
    return TableStyle(commands)


def get_session_info_table_style() -> TableStyle:
    """Return the table style for the session information section."""
    return TableStyle([
        ("FONTNAME",      (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("FONTNAME",      (0, 0), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR",     (0, 0), (0, -1), ReportColors.PRIMARY),
        ("TEXTCOLOR",     (1, 0), (1, -1), ReportColors.TEXT_DARK),
        ("ALIGN",         (0, 0), (0, -1), "LEFT"),
        ("ALIGN",         (1, 0), (1, -1), "LEFT"),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW",     (0, 0), (-1, -1), 0.3, ReportColors.LINE_THIN),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ])
