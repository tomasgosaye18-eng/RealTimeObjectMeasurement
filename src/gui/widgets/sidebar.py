"""
sidebar.py
==========
Sidebar navigation widget.
"""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QPushButton, QLabel, QFrame
from PySide6.QtCore import Qt, Signal
from typing import List, Tuple

from ..styles.colors import COLORS
from ..styles.theme import DIMENSIONS, SPACING, TYPOGRAPHY


class SidebarWidget(QFrame):
    """
    Sidebar navigation with page selection buttons.
    
    Pages:
    - Dashboard
    - Live Detection
    - Image Processing
    - Object Detection
    - Measurement
    - Calibration
    - Detection Comparison
    - Settings
    """
    
    page_changed = Signal(str)  # Emits page name
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self._pages: List[Tuple[str, str, str]] = [
            ("dashboard",        "📊", "Dashboard"),
            ("live_detection",   "📹", "Live Detection"),
            ("image_processing", "🖼", "Image Processing"),
            ("object_detection", "🎯", "Object Detection"),
            ("measurement",      "📏", "Measurement"),
            ("calibration",      "⚙",  "Calibration"),
            # --- Phase 10 pages ---
            ("history",          "🕑", "History"),
            ("analytics",        "📈", "Analytics"),
            ("reports",          "📄", "Reports"),
            # ---
            ("settings",         "⚙",  "Settings"),
        ]
        
        self._buttons = {}
        self._current_page = "dashboard"
        
        self._setup_ui()
        self._apply_style()
    
    def _setup_ui(self) -> None:
        """Setup UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(4)
        layout.setContentsMargins(8, 16, 8, 16)
        
        # App logo/title
        title = QLabel("CV Measurement")
        title.setObjectName("sidebarTitle")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        layout.addSpacing(16)
        
        # Navigation buttons
        _phase10_ids = {"history", "analytics", "reports"}
        _separator_added = False
        for page_id, icon, label in self._pages:
            # Insert a visual divider before the first Phase 10 page
            if page_id in _phase10_ids and not _separator_added:
                sep_label = QLabel("DATA  &  REPORTS")
                sep_label.setObjectName("sidebarSectionLabel")
                sep_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                layout.addSpacing(8)
                layout.addWidget(sep_label)
                _separator_added = True

            btn = self._create_nav_button(icon, label, page_id)
            self._buttons[page_id] = btn
            layout.addWidget(btn)
        
        layout.addStretch()
    
    def _create_nav_button(self, icon: str, label: str, page_id: str) -> QPushButton:
        """Create a navigation button."""
        btn = QPushButton(f"{icon}  {label}")
        btn.setObjectName("navButton")
        btn.setCheckable(True)
        btn.setFixedHeight(DIMENSIONS.SIDEBAR_ITEM_HEIGHT)
        btn.setCursor(Qt.PointingHandCursor)
        btn.clicked.connect(lambda: self._on_page_clicked(page_id))
        
        return btn
    
    def _on_page_clicked(self, page_id: str) -> None:
        """Handle page button click."""
        if page_id == self._current_page:
            return
        
        self.set_active_page(page_id)
        self.page_changed.emit(page_id)
    
    def set_active_page(self, page_id: str) -> None:
        """Set the active page."""
        for btn in self._buttons.values():
            btn.setChecked(False)
        if page_id in self._buttons:
            self._buttons[page_id].setChecked(True)
            self._current_page = page_id

    def refresh_colors(self, mode: str) -> None:
        """Re-apply sidebar stylesheet after a theme switch."""
        from src.gui.styles.colors import DARK_COLORS, LIGHT_COLORS
        C = DARK_COLORS if mode == "dark" else LIGHT_COLORS
        self.setStyleSheet(f"""
            QFrame#sidebar {{
                background: {C.BACKGROUND_MEDIUM};
                border-right: 1px solid {C.BORDER_SUBTLE};
            }}
            QLabel#sidebarTitle {{
                color: {C.TEXT_PRIMARY};
                font-size: {TYPOGRAPHY.FONT_SIZE_TITLE}pt;
                font-weight: {TYPOGRAPHY.WEIGHT_BOLD};
                padding: 8px;
            }}
            QPushButton#navButton {{
                background: transparent;
                color: {C.TEXT_SECONDARY};
                border: none;
                border-radius: {DIMENSIONS.RADIUS_MEDIUM}px;
                text-align: left;
                padding-left: 16px;
                font-size: {TYPOGRAPHY.FONT_SIZE_NORMAL}pt;
                font-weight: {TYPOGRAPHY.WEIGHT_MEDIUM};
            }}
            QPushButton#navButton:hover {{
                background: {C.BACKGROUND_HOVER};
                color: {C.TEXT_PRIMARY};
            }}
            QPushButton#navButton:checked {{
                background: {C.ACCENT_PRIMARY};
                color: {C.TEXT_INVERTED};
                font-weight: {TYPOGRAPHY.WEIGHT_SEMIBOLD};
            }}
            QLabel#sidebarSectionLabel {{
                color: {C.TEXT_DISABLED};
                font-size: 7pt;
                font-weight: {TYPOGRAPHY.WEIGHT_BOLD};
                letter-spacing: 1px;
                padding-left: 16px;
                padding-top: 4px;
                padding-bottom: 2px;
            }}
        """)
    
    def _apply_style(self) -> None:
        """Apply sidebar styling."""
        self.setObjectName("sidebar")
        self.setFixedWidth(DIMENSIONS.SIDEBAR_WIDTH)
        self.setFrameShape(QFrame.StyledPanel)
        
        self.setStyleSheet(f"""
            QFrame#sidebar {{
                background: {COLORS.BACKGROUND_MEDIUM};
                border-right: 1px solid {COLORS.BORDER_SUBTLE};
            }}
            QLabel#sidebarTitle {{
                color: {COLORS.TEXT_PRIMARY};
                font-size: {TYPOGRAPHY.FONT_SIZE_TITLE}pt;
                font-weight: {TYPOGRAPHY.WEIGHT_BOLD};
                padding: 8px;
            }}
            QPushButton#navButton {{
                background: transparent;
                color: {COLORS.TEXT_SECONDARY};
                border: none;
                border-radius: {DIMENSIONS.RADIUS_MEDIUM}px;
                text-align: left;
                padding-left: 16px;
                font-size: {TYPOGRAPHY.FONT_SIZE_NORMAL}pt;
                font-weight: {TYPOGRAPHY.WEIGHT_MEDIUM};
            }}
            QPushButton#navButton:hover {{
                background: {COLORS.BACKGROUND_HOVER};
                color: {COLORS.TEXT_PRIMARY};
            }}
            QPushButton#navButton:checked {{
                background: {COLORS.ACCENT_PRIMARY};
                color: {COLORS.TEXT_INVERTED};
                font-weight: {TYPOGRAPHY.WEIGHT_SEMIBOLD};
            }}
            QLabel#sidebarSectionLabel {{
                color: {COLORS.TEXT_DISABLED};
                font-size: 7pt;
                font-weight: {TYPOGRAPHY.WEIGHT_BOLD};
                letter-spacing: 1px;
                padding-left: 16px;
                padding-top: 4px;
                padding-bottom: 2px;
            }}
        """)
