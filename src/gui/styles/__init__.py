"""
src.gui.styles
==============
Dark / light theme styling system.

get_stylesheet(mode)  — returns a full QSS string for "dark" or "light".
load_stylesheet()     — legacy helper (always dark).
"""

from .colors import Colors, COLORS, DARK_COLORS, LIGHT_COLORS, ColorPalette
from .theme import Theme, TYPOGRAPHY, SPACING, DIMENSIONS, ANIMATION

__all__ = [
    "Colors", "COLORS", "DARK_COLORS", "LIGHT_COLORS", "ColorPalette",
    "Theme", "TYPOGRAPHY", "SPACING", "DIMENSIONS", "ANIMATION",
    "load_stylesheet", "get_stylesheet",
]


def get_stylesheet(mode: str = "dark") -> str:
    """
    Return the complete QSS stylesheet for the given *mode*.

    Parameters
    ----------
    mode : str
        ``"dark"`` (default) or ``"light"``.
    """
    C = DARK_COLORS if mode == "dark" else LIGHT_COLORS
    T = TYPOGRAPHY
    D = DIMENSIONS

    # Sidebar accent line color
    sidebar_bg      = C.BACKGROUND_MEDIUM
    sidebar_border  = C.BORDER_SUBTLE
    sidebar_active  = C.ACCENT_PRIMARY

    return f"""
/* ============================================================
   Real-Time Object Measurement — Application Stylesheet
   Mode: {mode}
   ============================================================ */

* {{
    font-family: {T.FONT_FAMILY};
    font-size: {T.FONT_SIZE_NORMAL}pt;
    color: {C.TEXT_PRIMARY};
    outline: none;
}}

QMainWindow {{
    background-color: {C.BACKGROUND_DARK};
}}

QWidget {{
    background-color: transparent;
    color: {C.TEXT_PRIMARY};
}}

/* ---------- Scrollbars ---------- */
QScrollBar:vertical {{
    background: {C.BACKGROUND_MEDIUM};
    width: 8px;
    border: none;
    border-radius: 4px;
}}
QScrollBar::handle:vertical {{
    background: {C.BORDER_MEDIUM};
    border-radius: 4px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{ background: {C.ACCENT_PRIMARY}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}

QScrollBar:horizontal {{
    background: {C.BACKGROUND_MEDIUM};
    height: 8px;
    border: none;
    border-radius: 4px;
}}
QScrollBar::handle:horizontal {{
    background: {C.BORDER_MEDIUM};
    border-radius: 4px;
    min-width: 30px;
}}
QScrollBar::handle:horizontal:hover {{ background: {C.ACCENT_PRIMARY}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}

/* ---------- Push Buttons ---------- */
QPushButton {{
    background-color: {C.BACKGROUND_LIGHT};
    color: {C.TEXT_PRIMARY};
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: {D.RADIUS_MEDIUM}px;
    padding: 6px 16px;
    min-height: {D.BUTTON_HEIGHT}px;
    font-size: {T.FONT_SIZE_NORMAL}pt;
    font-weight: {T.WEIGHT_MEDIUM};
}}
QPushButton:hover {{
    background-color: {C.BACKGROUND_HOVER};
    border-color: {C.ACCENT_PRIMARY};
}}
QPushButton:pressed {{ background-color: {C.BACKGROUND_MEDIUM}; }}
QPushButton:disabled {{
    background-color: {C.BACKGROUND_MEDIUM};
    color: {C.TEXT_DISABLED};
    border-color: {C.BORDER_SUBTLE};
}}
QPushButton[class="primary"] {{
    background-color: {C.ACCENT_PRIMARY};
    color: {C.TEXT_INVERTED};
    border-color: {C.ACCENT_PRIMARY};
    font-weight: {T.WEIGHT_SEMIBOLD};
}}
QPushButton[class="primary"]:hover {{
    background-color: {C.ACCENT_PRIMARY_HOVER};
    border-color: {C.ACCENT_PRIMARY_HOVER};
}}
QPushButton[class="primary"]:pressed {{ background-color: {C.ACCENT_PRIMARY_PRESSED}; }}
QPushButton[class="success"] {{ background-color: {C.SUCCESS}; color: white; border-color: {C.SUCCESS}; }}
QPushButton[class="success"]:hover {{ background-color: {C.SUCCESS_LIGHT}; }}
QPushButton[class="danger"]  {{ background-color: {C.ERROR};   color: white; border-color: {C.ERROR};   }}
QPushButton[class="danger"]:hover  {{ background-color: {C.ERROR_LIGHT};   }}
QPushButton[class="warning"] {{ background-color: {C.WARNING}; color: {C.TEXT_INVERTED}; border-color: {C.WARNING}; }}

/* ---------- Line Edits ---------- */
QLineEdit {{
    background-color: {C.BACKGROUND_MEDIUM};
    color: {C.TEXT_PRIMARY};
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: {D.RADIUS_MEDIUM}px;
    padding: 4px 10px;
    min-height: {D.INPUT_HEIGHT}px;
    selection-background-color: {C.ACCENT_PRIMARY};
}}
QLineEdit:focus {{
    border-color: {C.ACCENT_PRIMARY};
    background-color: {C.BACKGROUND_LIGHT};
}}
QLineEdit:disabled {{ color: {C.TEXT_DISABLED}; border-color: {C.BORDER_SUBTLE}; }}
QLineEdit:read-only {{ background-color: {C.BACKGROUND_DARK}; color: {C.TEXT_SECONDARY}; }}

/* ---------- Combo Boxes ---------- */
QComboBox {{
    background-color: {C.BACKGROUND_MEDIUM};
    color: {C.TEXT_PRIMARY};
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: {D.RADIUS_MEDIUM}px;
    padding: 4px 10px;
}}
QComboBox:focus {{ border-color: {C.ACCENT_PRIMARY}; }}
QComboBox:hover {{ border-color: {C.BORDER_STRONG}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid {C.TEXT_PRIMARY};
    margin-right: 6px;
    width: 0px;
    height: 0px;
}}
QComboBox QAbstractItemView {{
    background-color: {C.BACKGROUND_LIGHT};
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: {D.RADIUS_MEDIUM}px;
    selection-background-color: {C.ACCENT_PRIMARY};
    color: {C.TEXT_PRIMARY};
    padding: 4px;
}}

/* ---------- Spin Boxes ---------- */
QSpinBox, QDoubleSpinBox {{
    background-color: {C.BACKGROUND_MEDIUM};
    color: {C.TEXT_PRIMARY};
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: {D.RADIUS_MEDIUM}px;
    padding: 2px 24px 2px 8px;
}}
QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {C.ACCENT_PRIMARY}; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    background: {C.BACKGROUND_HOVER};
    border: none;
    border-left: 1px solid {C.BORDER_MEDIUM};
    border-bottom: 1px solid {C.BORDER_SUBTLE};
    border-radius: 0 {D.RADIUS_MEDIUM}px 0 0;
    width: 20px;
    subcontrol-position: top right;
    subcontrol-origin: padding;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover {{
    background: {C.BORDER_MEDIUM};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid {C.TEXT_PRIMARY};
    width: 0px;
    height: 0px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background: {C.BACKGROUND_HOVER};
    border: none;
    border-left: 1px solid {C.BORDER_MEDIUM};
    border-radius: 0 0 {D.RADIUS_MEDIUM}px 0;
    width: 20px;
    subcontrol-position: bottom right;
    subcontrol-origin: padding;
}}
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {C.BORDER_MEDIUM};
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {C.TEXT_PRIMARY};
    width: 0px;
    height: 0px;
}}

/* ---------- Sliders ---------- */
QSlider::groove:horizontal {{
    background: {C.BORDER_MEDIUM};
    height: 4px;
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {C.ACCENT_PRIMARY};
    border: 2px solid {C.ACCENT_PRIMARY};
    width: 14px;
    height: 14px;
    border-radius: 7px;
    margin: -5px 0;
}}
QSlider::handle:horizontal:hover {{ background: {C.ACCENT_PRIMARY_HOVER}; }}
QSlider::sub-page:horizontal {{ background: {C.ACCENT_PRIMARY}; border-radius: 2px; }}

/* ---------- Check Boxes ---------- */
QCheckBox {{ spacing: 8px; color: {C.TEXT_PRIMARY}; }}
QCheckBox::indicator {{
    width: 16px; height: 16px;
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: {D.RADIUS_SMALL}px;
    background: {C.BACKGROUND_MEDIUM};
}}
QCheckBox::indicator:checked {{ background: {C.ACCENT_PRIMARY}; border-color: {C.ACCENT_PRIMARY}; }}
QCheckBox::indicator:hover {{ border-color: {C.ACCENT_PRIMARY}; }}

/* ---------- Radio Buttons ---------- */
QRadioButton {{ spacing: 8px; color: {C.TEXT_PRIMARY}; }}
QRadioButton::indicator {{
    width: 16px; height: 16px;
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: 8px;
    background: {C.BACKGROUND_MEDIUM};
}}
QRadioButton::indicator:checked {{ background: {C.ACCENT_PRIMARY}; border-color: {C.ACCENT_PRIMARY}; }}

/* ---------- Labels ---------- */
QLabel {{ background: transparent; color: {C.TEXT_PRIMARY}; border: none; }}
QLabel[class="title"] {{
    font-size: {T.FONT_SIZE_TITLE}pt;
    font-weight: {T.WEIGHT_BOLD};
    color: {C.TEXT_PRIMARY};
}}
QLabel[class="heading"] {{
    font-size: {T.FONT_SIZE_LARGE}pt;
    font-weight: {T.WEIGHT_SEMIBOLD};
    color: {C.TEXT_PRIMARY};
}}
QLabel[class="secondary"] {{ color: {C.TEXT_SECONDARY}; font-size: {T.FONT_SIZE_NORMAL}pt; }}
QLabel[class="small"]     {{ color: {C.TEXT_SECONDARY}; font-size: {T.FONT_SIZE_SMALL}pt; }}
QLabel[class="success"]   {{ color: {C.SUCCESS}; }}
QLabel[class="error"]     {{ color: {C.ERROR}; }}
QLabel[class="warning"]   {{ color: {C.WARNING}; }}
QLabel[class="mono"] {{
    font-family: {T.FONT_FAMILY_MONO};
    font-size: {T.FONT_SIZE_SMALL}pt;
    color: {C.TEXT_SECONDARY};
}}

/* ---------- Group Boxes ---------- */
QGroupBox {{
    background: {C.BACKGROUND_LIGHT};
    border: 1px solid {C.BORDER_SUBTLE};
    border-radius: {D.RADIUS_LARGE}px;
    margin-top: 20px;
    padding: 6px 8px 8px 8px;
    font-weight: {T.WEIGHT_SEMIBOLD};
    color: {C.TEXT_PRIMARY};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 8px;
    color: {C.TEXT_SECONDARY};
    font-size: {T.FONT_SIZE_SMALL}pt;
    font-weight: {T.WEIGHT_SEMIBOLD};
    left: 12px;
}}

/* ---------- Tab Widget ---------- */
QTabWidget::pane {{
    background: {C.BACKGROUND_LIGHT};
    border: 1px solid {C.BORDER_SUBTLE};
    border-radius: {D.RADIUS_MEDIUM}px;
    top: -1px;
}}
QTabBar::tab {{
    background: {C.BACKGROUND_MEDIUM};
    color: {C.TEXT_SECONDARY};
    border: 1px solid {C.BORDER_SUBTLE};
    border-bottom: none;
    border-radius: {D.RADIUS_MEDIUM}px {D.RADIUS_MEDIUM}px 0 0;
    padding: 8px 16px;
    min-width: 100px;
    margin-right: 2px;
}}
QTabBar::tab:selected {{
    background: {C.BACKGROUND_LIGHT};
    color: {C.TEXT_PRIMARY};
    border-color: {C.BORDER_MEDIUM};
    border-bottom: 2px solid {C.ACCENT_PRIMARY};
}}
QTabBar::tab:hover:!selected {{ background: {C.BACKGROUND_HOVER}; color: {C.TEXT_PRIMARY}; }}

/* ---------- Tables ---------- */
QTableWidget {{
    background-color: {C.BACKGROUND_LIGHT};
    border: 1px solid {C.BORDER_SUBTLE};
    border-radius: {D.RADIUS_MEDIUM}px;
    gridline-color: {C.BORDER_SUBTLE};
    color: {C.TEXT_PRIMARY};
    selection-background-color: {Colors.with_alpha(C.ACCENT_PRIMARY, 0.3)};
    selection-color: {C.TEXT_PRIMARY};
}}
QTableWidget::item {{ padding: 6px 10px; border: none; }}
QTableWidget::item:selected {{ background-color: {Colors.with_alpha(C.ACCENT_PRIMARY, 0.2)}; }}

QHeaderView::section {{
    background-color: {C.BACKGROUND_MEDIUM};
    color: {C.TEXT_SECONDARY};
    border: none;
    border-right: 1px solid {C.BORDER_SUBTLE};
    border-bottom: 1px solid {C.BORDER_MEDIUM};
    padding: 8px 10px;
    font-weight: {T.WEIGHT_SEMIBOLD};
    font-size: {T.FONT_SIZE_SMALL}pt;
}}
QHeaderView::section:last {{ border-right: none; }}

/* ---------- Tree Widget ---------- */
QTreeWidget {{
    background-color: {C.BACKGROUND_LIGHT};
    border: 1px solid {C.BORDER_SUBTLE};
    border-radius: {D.RADIUS_MEDIUM}px;
    color: {C.TEXT_PRIMARY};
    selection-background-color: {Colors.with_alpha(C.ACCENT_PRIMARY, 0.2)};
}}
QTreeWidget::item {{ padding: 4px 6px; }}
QTreeWidget::item:selected {{ background-color: {Colors.with_alpha(C.ACCENT_PRIMARY, 0.2)}; color: {C.TEXT_PRIMARY}; }}
QTreeWidget::item:hover {{ background-color: {C.BACKGROUND_HOVER}; }}
QTreeWidget QHeaderView::section {{
    background-color: {C.BACKGROUND_MEDIUM};
    color: {C.TEXT_SECONDARY};
    border: none;
    border-right: 1px solid {C.BORDER_SUBTLE};
    border-bottom: 1px solid {C.BORDER_MEDIUM};
    padding: 6px 8px;
    font-weight: {T.WEIGHT_SEMIBOLD};
    font-size: {T.FONT_SIZE_SMALL}pt;
}}

/* ---------- Progress Bar ---------- */
QProgressBar {{
    background: {C.BACKGROUND_MEDIUM};
    border: 1px solid {C.BORDER_SUBTLE};
    border-radius: {D.RADIUS_SMALL}px;
    height: 8px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{ background: {C.ACCENT_PRIMARY}; border-radius: {D.RADIUS_SMALL}px; }}

/* ---------- Tool Buttons ---------- */
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: {D.RADIUS_SMALL}px;
    padding: 4px;
    color: {C.TEXT_SECONDARY};
}}
QToolButton:hover {{
    background: {C.BACKGROUND_HOVER};
    border-color: {C.BORDER_SUBTLE};
    color: {C.TEXT_PRIMARY};
}}
QToolButton:pressed {{ background: {C.BACKGROUND_MEDIUM}; }}

/* ---------- Status Bar ---------- */
QStatusBar {{
    background: {C.BACKGROUND_MEDIUM};
    border-top: 1px solid {C.BORDER_SUBTLE};
    color: {C.TEXT_SECONDARY};
    font-size: {T.FONT_SIZE_SMALL}pt;
    padding: 2px 8px;
    min-height: {D.STATUSBAR_HEIGHT}px;
}}
QStatusBar::item {{
    border: none;
    border-right: 1px solid {C.BORDER_SUBTLE};
    padding: 0 8px;
}}

/* ---------- Separators ---------- */
QFrame[frameShape="4"], QFrame[frameShape="HLine"] {{
    background: {C.BORDER_SUBTLE};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}
QFrame[frameShape="5"], QFrame[frameShape="VLine"] {{
    background: {C.BORDER_SUBTLE};
    border: none;
    max-width: 1px;
    min-width: 1px;
}}

/* ---------- Tooltips ---------- */
QToolTip {{
    background: {C.BACKGROUND_LIGHT};
    color: {C.TEXT_PRIMARY};
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: {D.RADIUS_SMALL}px;
    padding: 4px 8px;
    font-size: {T.FONT_SIZE_SMALL}pt;
}}

/* ---------- Message / File Dialog ---------- */
QMessageBox {{ background: {C.BACKGROUND_MEDIUM}; }}
QMessageBox QLabel {{ color: {C.TEXT_PRIMARY}; }}
QFileDialog {{ background: {C.BACKGROUND_MEDIUM}; color: {C.TEXT_PRIMARY}; }}

/* ---------- Text Edit ---------- */
QTextEdit, QPlainTextEdit {{
    background: {C.BACKGROUND_MEDIUM};
    color: {C.TEXT_PRIMARY};
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: {D.RADIUS_MEDIUM}px;
    padding: 8px;
    selection-background-color: {C.ACCENT_PRIMARY};
}}
QTextEdit:focus, QPlainTextEdit:focus {{ border-color: {C.ACCENT_PRIMARY}; }}

/* ---------- List Widget ---------- */
QListWidget {{
    background: {C.BACKGROUND_LIGHT};
    border: 1px solid {C.BORDER_SUBTLE};
    border-radius: {D.RADIUS_MEDIUM}px;
    color: {C.TEXT_PRIMARY};
    outline: none;
}}
QListWidget::item {{
    padding: 6px 10px;
    border-radius: {D.RADIUS_SMALL}px;
    margin: 1px 4px;
}}
QListWidget::item:selected {{
    background: {Colors.with_alpha(C.ACCENT_PRIMARY, 0.2)};
    color: {C.TEXT_PRIMARY};
}}
QListWidget::item:hover {{ background: {C.BACKGROUND_HOVER}; }}

/* ---------- Card panels (create_card_widget) ---------- */
QFrame#card {{
    background: {C.BACKGROUND_LIGHT};
    border: 1px solid {C.BORDER_SUBTLE};
    border-radius: {D.RADIUS_LARGE}px;
    padding: {T.FONT_SIZE_NORMAL}px;
}}

/* ---------- Date Edit ---------- */
QDateEdit {{
    background-color: {C.BACKGROUND_MEDIUM};
    color: {C.TEXT_PRIMARY};
    border: 1px solid {C.BORDER_MEDIUM};
    border-radius: {D.RADIUS_MEDIUM}px;
    padding: 4px 10px;
    min-height: {D.INPUT_HEIGHT}px;
}}
QDateEdit:focus {{ border-color: {C.ACCENT_PRIMARY}; }}
QDateEdit::drop-down {{ border: none; width: 24px; }}
QCalendarWidget QToolButton {{ color: {C.TEXT_PRIMARY}; background: {C.BACKGROUND_MEDIUM}; }}
QCalendarWidget QMenu {{ background: {C.BACKGROUND_LIGHT}; color: {C.TEXT_PRIMARY}; }}
QCalendarWidget QWidget#qt_calendar_navigationbar {{ background: {C.BACKGROUND_MEDIUM}; }}
""".strip()


def load_stylesheet() -> str:
    """Legacy helper — always returns dark stylesheet."""
    return get_stylesheet("dark")
