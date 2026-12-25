"""
control_panel.py
================
Control panel widget with styled buttons and controls.
"""

from PySide6.QtWidgets import QFrame, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QWidget
from PySide6.QtCore import Qt, Signal
from typing import Optional

from ..styles.colors import COLORS
from ..styles.theme import DIMENSIONS, SPACING
from ..utils.ui_helpers import UIHelpers


class ControlPanel(QFrame):
    """Reusable control panel container with header."""
    
    def __init__(self, title: str = "Controls", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._title = title
        self._setup_ui()
        self._apply_style()
    
    def _setup_ui(self) -> None:
        """Setup UI."""
        self._main_layout = QVBoxLayout(self)
        self._main_layout.setSpacing(SPACING.PADDING_MEDIUM)
        self._main_layout.setContentsMargins(
            SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM,
            SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM
        )
        
        # Header
        self._title_label = UIHelpers.create_label(self._title, "heading")
        self._main_layout.addWidget(self._title_label)
        
        # Content area
        self._content_layout = QVBoxLayout()
        self._content_layout.setSpacing(SPACING.PADDING_SMALL)
        self._main_layout.addLayout(self._content_layout)
        
        self._main_layout.addStretch()
    
    def _apply_style(self) -> None:
        """Apply styling."""
        self.setObjectName("controlPanel")
        self.setFrameShape(QFrame.StyledPanel)
        self._do_style()

    def _do_style(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        self.setStyleSheet(f"""
            QFrame#controlPanel {{
                background: {C.BACKGROUND_LIGHT};
                border: 1px solid {C.BORDER_SUBTLE};
                border-radius: {DIMENSIONS.RADIUS_LARGE}px;
            }}
        """)

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_style()

    def add_widget(self, widget: QWidget) -> None:
        """Add widget to content area."""
        self._content_layout.addWidget(widget)
    
    def add_layout(self, layout) -> None:
        """Add layout to content area."""
        self._content_layout.addLayout(layout)
    
    def get_content_layout(self):
        """Get content layout for direct manipulation."""
        return self._content_layout
