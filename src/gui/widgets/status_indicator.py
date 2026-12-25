"""
status_indicator.py
===================
Status indicator widget with color-coded states.
"""

from PySide6.QtWidgets import QWidget, QLabel, QHBoxLayout
from PySide6.QtCore import Qt, Property
from PySide6.QtGui import QPainter, QColor
from enum import Enum
from typing import Optional

from ..styles.colors import COLORS
from ..styles.theme import DIMENSIONS, SPACING


class IndicatorStatus(Enum):
    """Status indicator states."""
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"
    INFO = "info"
    INACTIVE = "inactive"


class StatusIndicator(QWidget):
    """
    Visual status indicator with colored dot and label.
    
    States:
    - SUCCESS: Green (connected, active, operational)
    - WARNING: Orange (processing, attention needed)
    - ERROR: Red (error, disconnected, failed)
    - INFO: Blue (information)
    - INACTIVE: Gray (inactive, disabled)
    """
    
    def __init__(
        self,
        label: str = "",
        status: IndicatorStatus = IndicatorStatus.INACTIVE,
        parent: Optional[QWidget] = None
    ):
        """
        Initialize status indicator.
        
        Parameters
        ----------
        label : str
            Status label text
        status : IndicatorStatus
            Initial status
        parent : Optional[QWidget]
            Parent widget
        """
        super().__init__(parent)
        
        self._status = status
        self._label_text = label
        self._dot_size = 8
        
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        """Setup UI components."""
        layout = QHBoxLayout(self)
        layout.setSpacing(SPACING.PADDING_SMALL)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Status dot (custom painted)
        self._dot_widget = QWidget()
        self._dot_widget.setFixedSize(self._dot_size, self._dot_size)
        self._dot_widget.paintEvent = self._paint_dot
        
        # Status label
        self._label = QLabel(self._label_text)
        self._label.setProperty("class", "small")
        
        layout.addWidget(self._dot_widget)
        layout.addWidget(self._label)
        layout.addStretch()
    
    def _paint_dot(self, event) -> None:
        """Paint the status dot."""
        painter = QPainter(self._dot_widget)
        painter.setRenderHint(QPainter.Antialiasing)
        
        color_map = {
            IndicatorStatus.SUCCESS: COLORS.SUCCESS,
            IndicatorStatus.WARNING: COLORS.WARNING,
            IndicatorStatus.ERROR: COLORS.ERROR,
            IndicatorStatus.INFO: COLORS.INFO,
            IndicatorStatus.INACTIVE: COLORS.TEXT_DISABLED,
        }
        
        color = QColor(color_map.get(self._status, COLORS.TEXT_DISABLED))
        painter.setBrush(color)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(0, 0, self._dot_size, self._dot_size)
    
    def set_status(self, status: IndicatorStatus, label: Optional[str] = None) -> None:
        """
        Update status and optionally label.
        
        Parameters
        ----------
        status : IndicatorStatus
            New status
        label : Optional[str]
            New label text
        """
        self._status = status
        
        if label is not None:
            self._label_text = label
            self._label.setText(label)
        
        self._dot_widget.update()
    
    def get_status(self) -> IndicatorStatus:
        """Get current status."""
        return self._status
    
    def set_label(self, label: str) -> None:
        """Set label text."""
        self._label_text = label
        self._label.setText(label)
    
    def get_label(self) -> str:
        """Get label text."""
        return self._label_text
    
    # Qt properties
    @Property(str)
    def label(self) -> str:
        return self._label_text
    
    @label.setter
    def label(self, value: str) -> None:
        self.set_label(value)
