"""
notification_widget.py
======================
Notification widget for displaying transient user messages.
"""

from PySide6.QtWidgets import QWidget, QLabel, QHBoxLayout, QPushButton
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QIcon
from enum import Enum
from typing import Optional

from ..styles.colors import COLORS
from ..styles.theme import DIMENSIONS, SPACING


class NotificationLevel(Enum):
    """Notification severity levels."""
    INFO = "info"
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"


class NotificationWidget(QWidget):
    """
    Dismissible notification banner.
    
    Shows a colored banner with a message and auto-dismiss after timeout.
    """
    
    dismissed = Signal()
    
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._setup_ui()
        self.hide()
    
    def _setup_ui(self) -> None:
        """Setup UI."""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)
        
        self._icon_label = QLabel("ℹ")
        self._icon_label.setObjectName("notifIcon")
        layout.addWidget(self._icon_label)
        
        self._message_label = QLabel()
        self._message_label.setWordWrap(True)
        self._message_label.setObjectName("notifMessage")
        layout.addWidget(self._message_label, 1)
        
        dismiss_btn = QPushButton("✕")
        dismiss_btn.setFixedSize(20, 20)
        dismiss_btn.setObjectName("notifDismiss")
        dismiss_btn.clicked.connect(self._dismiss)
        layout.addWidget(dismiss_btn)
        
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._dismiss)
    
    def show_message(
        self,
        message: str,
        level: NotificationLevel = NotificationLevel.INFO,
        duration_ms: int = 4000
    ) -> None:
        """
        Display a notification message.
        
        Parameters
        ----------
        message : str
            Message text
        level : NotificationLevel
            Severity level affecting color
        duration_ms : int
            Auto-dismiss after milliseconds (0 = no auto-dismiss)
        """
        icons = {
            NotificationLevel.INFO: "ℹ",
            NotificationLevel.SUCCESS: "✓",
            NotificationLevel.WARNING: "⚠",
            NotificationLevel.ERROR: "✕",
        }
        colors = {
            NotificationLevel.INFO: (COLORS.INFO, "#1a3a5a"),
            NotificationLevel.SUCCESS: (COLORS.SUCCESS, "#1a3a1a"),
            NotificationLevel.WARNING: (COLORS.WARNING, "#3a2a00"),
            NotificationLevel.ERROR: (COLORS.ERROR, "#3a1a1a"),
        }
        
        fg_color, bg_color = colors[level]
        icon = icons[level]
        
        self._icon_label.setText(icon)
        self._message_label.setText(message)
        
        self.setStyleSheet(f"""
            QWidget {{
                background: {bg_color};
                border: 1px solid {fg_color};
                border-radius: {DIMENSIONS.RADIUS_MEDIUM}px;
            }}
            QLabel#notifIcon {{
                color: {fg_color};
                font-weight: bold;
                font-size: 12pt;
                background: transparent;
                border: none;
            }}
            QLabel#notifMessage {{
                color: {COLORS.TEXT_PRIMARY};
                font-size: 10pt;
                background: transparent;
                border: none;
            }}
            QPushButton#notifDismiss {{
                background: transparent;
                border: none;
                color: {COLORS.TEXT_SECONDARY};
                font-size: 10pt;
                border-radius: 10px;
            }}
            QPushButton#notifDismiss:hover {{
                color: {COLORS.TEXT_PRIMARY};
                background: {COLORS.BACKGROUND_HOVER};
            }}
        """)
        
        self.show()
        
        if duration_ms > 0:
            self._timer.stop()
            self._timer.start(duration_ms)
    
    def show_info(self, message: str, duration_ms: int = 4000) -> None:
        """Show info notification."""
        self.show_message(message, NotificationLevel.INFO, duration_ms)
    
    def show_success(self, message: str, duration_ms: int = 3000) -> None:
        """Show success notification."""
        self.show_message(message, NotificationLevel.SUCCESS, duration_ms)
    
    def show_warning(self, message: str, duration_ms: int = 5000) -> None:
        """Show warning notification."""
        self.show_message(message, NotificationLevel.WARNING, duration_ms)
    
    def show_error(self, message: str, duration_ms: int = 0) -> None:
        """Show error notification (no auto-dismiss by default)."""
        self.show_message(message, NotificationLevel.ERROR, duration_ms)
    
    def _dismiss(self) -> None:
        """Dismiss the notification."""
        self._timer.stop()
        self.hide()
        self.dismissed.emit()
