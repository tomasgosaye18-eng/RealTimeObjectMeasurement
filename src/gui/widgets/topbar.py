"""
topbar.py
=========
Top bar widget with title, status indicators, and dark/light mode toggle.
"""

from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel, QFrame, QPushButton
from PySide6.QtCore import Qt, Signal
from typing import Optional

from ..styles.colors import COLORS
from ..styles.theme import DIMENSIONS, SPACING, TYPOGRAPHY
from ..utils.ui_helpers import UIHelpers
from .status_indicator import StatusIndicator, IndicatorStatus


class TopBarWidget(QFrame):
    """
    Application top bar.

    Signals
    -------
    theme_toggle_requested :
        Emitted when the user clicks the ☀/🌙 button.
    """

    theme_toggle_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._dark_mode = True
        self._setup_ui()
        self._apply_style()

    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(24, 0, 24, 0)
        layout.setSpacing(16)

        # Page title
        self._title_label = QLabel("Dashboard")
        self._title_label.setObjectName("pageTitle")
        layout.addWidget(self._title_label)

        layout.addStretch()

        # Camera status
        self._camera_status = StatusIndicator(
            "Camera: Disconnected", IndicatorStatus.INACTIVE
        )
        layout.addWidget(self._camera_status)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setObjectName("topbarSep")
        layout.addWidget(sep)

        # Processing status
        self._processing_status = StatusIndicator("Ready", IndicatorStatus.SUCCESS)
        layout.addWidget(self._processing_status)

        # Separator
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.VLine)
        sep2.setObjectName("topbarSep")
        layout.addWidget(sep2)

        # Theme toggle button
        self._theme_btn = QPushButton("☀  Light")
        self._theme_btn.setObjectName("themeToggleBtn")
        self._theme_btn.setFixedWidth(100)
        self._theme_btn.setToolTip("Switch to Light Mode")
        self._theme_btn.setCursor(Qt.PointingHandCursor)
        self._theme_btn.clicked.connect(self._on_toggle_clicked)
        layout.addWidget(self._theme_btn)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_page_title(self, title: str) -> None:
        self._title_label.setText(title)

    def set_camera_status(self, connected: bool, label: Optional[str] = None) -> None:
        if connected:
            self._camera_status.set_status(
                IndicatorStatus.SUCCESS, label or "Camera: Connected"
            )
        else:
            self._camera_status.set_status(
                IndicatorStatus.INACTIVE, label or "Camera: Disconnected"
            )

    def set_processing_status(
        self, status: IndicatorStatus, label: Optional[str] = None
    ) -> None:
        self._processing_status.set_status(status, label or status.value.capitalize())

    def update_theme_button(self, dark_mode: bool) -> None:
        """Refresh the toggle button label after a theme switch."""
        self._dark_mode = dark_mode
        if dark_mode:
            self._theme_btn.setText("☀  Light")
            self._theme_btn.setToolTip("Switch to Light Mode")
        else:
            self._theme_btn.setText("🌙  Dark")
            self._theme_btn.setToolTip("Switch to Dark Mode")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _on_toggle_clicked(self) -> None:
        self.theme_toggle_requested.emit()

    def _apply_style(self) -> None:
        self.setObjectName("topbar")
        self.setFixedHeight(DIMENSIONS.TOPBAR_HEIGHT)
        self.setFrameShape(QFrame.StyledPanel)
        self._refresh_style()

    def refresh_colors(self, mode: str) -> None:
        """Called by MainWindow after a theme switch."""
        from src.gui.styles.colors import DARK_COLORS, LIGHT_COLORS
        C = DARK_COLORS if mode == "dark" else LIGHT_COLORS
        self._current_colors = C
        self._refresh_style_with(C, mode)
        self.update_theme_button(mode == "dark")

    def _refresh_style(self) -> None:
        from src.gui.styles.colors import DARK_COLORS
        self._refresh_style_with(DARK_COLORS, "dark")

    def _refresh_style_with(self, C, mode: str) -> None:
        btn_bg    = "#353A47" if mode == "dark" else "#E8ECF0"
        btn_hover = "#42475A" if mode == "dark" else "#D0D7E0"
        btn_text  = C.TEXT_PRIMARY

        self.setStyleSheet(f"""
            QFrame#topbar {{
                background: {C.BACKGROUND_MEDIUM};
                border-bottom: 1px solid {C.BORDER_SUBTLE};
            }}
            QLabel#pageTitle {{
                color: {C.TEXT_PRIMARY};
                font-size: {TYPOGRAPHY.FONT_SIZE_TITLE}pt;
                font-weight: {TYPOGRAPHY.WEIGHT_SEMIBOLD};
            }}
            QFrame#topbarSep {{
                background: {C.BORDER_MEDIUM};
                max-width: 1px;
            }}
            QPushButton#themeToggleBtn {{
                background: {btn_bg};
                color: {btn_text};
                border: 1px solid {C.BORDER_MEDIUM};
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 9pt;
                font-weight: 500;
            }}
            QPushButton#themeToggleBtn:hover {{
                background: {btn_hover};
                border-color: {C.ACCENT_PRIMARY};
            }}
        """)
