"""
metric_card.py
==============
Metric card widget for displaying key performance indicators.
"""

from PySide6.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout, QFrame
)
from PySide6.QtCore import Qt
from typing import Optional, Union

from ..styles.colors import COLORS
from ..styles.theme import DIMENSIONS, SPACING, TYPOGRAPHY


class MetricCard(QFrame):
    """
    Card widget for displaying a single metric with label, value, and unit.
    
    Visual design:
    - Dark background card
    - Large value display
    - Small label above
    - Optional unit suffix
    - Optional icon/emoji
    """
    
    def __init__(
        self,
        title: str,
        value: Union[str, int, float] = "—",
        unit: str = "",
        icon: str = "",
        status_color: Optional[str] = None,
        parent: Optional[QWidget] = None
    ):
        """
        Initialize metric card.
        
        Parameters
        ----------
        title : str
            Metric name/label
        value : Union[str, int, float]
            Initial value to display
        unit : str
            Unit suffix (e.g., "FPS", "cm", "%")
        icon : str
            Emoji or unicode icon
        status_color : Optional[str]
            Override accent color (hex)
        parent : Optional[QWidget]
            Parent widget
        """
        super().__init__(parent)
        
        self._title = title
        self._value = str(value)
        self._unit = unit
        self._icon = icon
        self._status_color = status_color or COLORS.ACCENT_PRIMARY
        
        self._setup_ui()
        self._apply_style()
    
    def _setup_ui(self) -> None:
        """Setup UI components."""
        layout = QVBoxLayout(self)
        layout.setSpacing(SPACING.PADDING_SMALL)
        layout.setContentsMargins(
            SPACING.PADDING_MEDIUM,
            SPACING.PADDING_MEDIUM,
            SPACING.PADDING_MEDIUM,
            SPACING.PADDING_MEDIUM
        )
        
        # Header row (icon + title)
        header = QHBoxLayout()
        header.setSpacing(SPACING.PADDING_SMALL)
        
        if self._icon:
            icon_label = QLabel(self._icon)
            icon_label.setObjectName("cardIcon")
            header.addWidget(icon_label)
        
        self._title_label = QLabel(self._title)
        self._title_label.setObjectName("cardTitle")
        header.addWidget(self._title_label)
        header.addStretch()
        
        layout.addLayout(header)
        layout.addStretch()
        
        # Value row
        value_layout = QHBoxLayout()
        value_layout.setSpacing(4)
        value_layout.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        
        self._value_label = QLabel(self._value)
        self._value_label.setObjectName("cardValue")
        value_layout.addWidget(self._value_label)
        
        if self._unit:
            self._unit_label = QLabel(self._unit)
            self._unit_label.setObjectName("cardUnit")
            value_layout.addWidget(self._unit_label)
        
        value_layout.addStretch()
        layout.addLayout(value_layout)
    
    def _apply_style(self) -> None:
        """Apply card styling."""
        self.setObjectName("metricCard")
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumSize(DIMENSIONS.METRIC_CARD_WIDTH, DIMENSIONS.METRIC_CARD_HEIGHT)
        self._refresh_style()

    def _refresh_style(self) -> None:
        from src.gui.styles.theme_manager import theme_manager
        from src.gui.styles.colors import DARK_COLORS, LIGHT_COLORS
        C = DARK_COLORS if theme_manager.is_dark() else LIGHT_COLORS
        self.setStyleSheet(f"""
            QFrame#metricCard {{
                background: {C.BACKGROUND_LIGHT};
                border: 1px solid {C.BORDER_SUBTLE};
                border-radius: {DIMENSIONS.RADIUS_LARGE}px;
            }}
            QFrame#metricCard:hover {{
                border-color: {C.BORDER_MEDIUM};
                background: {C.BACKGROUND_HOVER};
            }}
            QLabel#cardTitle {{
                color: {C.TEXT_SECONDARY};
                font-size: {TYPOGRAPHY.FONT_SIZE_SMALL}pt;
                font-weight: {TYPOGRAPHY.WEIGHT_MEDIUM};
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }}
            QLabel#cardValue {{
                color: {C.TEXT_PRIMARY};
                font-size: {TYPOGRAPHY.FONT_SIZE_XLARGE}pt;
                font-weight: {TYPOGRAPHY.WEIGHT_BOLD};
            }}
            QLabel#cardUnit {{
                color: {C.TEXT_SECONDARY};
                font-size: {TYPOGRAPHY.FONT_SIZE_NORMAL}pt;
                font-weight: {TYPOGRAPHY.WEIGHT_NORMAL};
            }}
            QLabel#cardIcon {{
                font-size: {TYPOGRAPHY.FONT_SIZE_MEDIUM}pt;
            }}
        """)

    def refresh_colors(self, _mode: str = "") -> None:
        """Refresh colors after theme switch."""
        self._refresh_style()
    
    def set_value(
        self,
        value: Union[str, int, float],
        status_color: Optional[str] = None
    ) -> None:
        """
        Update displayed value.
        
        Parameters
        ----------
        value : Union[str, int, float]
            New value to display
        status_color : Optional[str]
            Optional color for the value (hex color)
        """
        self._value = str(value)
        self._value_label.setText(self._value)
        
        if status_color:
            self._value_label.setStyleSheet(
                f"color: {status_color}; "
                f"font-size: {TYPOGRAPHY.FONT_SIZE_XLARGE}pt; "
                f"font-weight: {TYPOGRAPHY.WEIGHT_BOLD};"
            )
    
    def get_value(self) -> str:
        """Get current displayed value."""
        return self._value
    
    def set_title(self, title: str) -> None:
        """Update card title."""
        self._title = title
        self._title_label.setText(title)
    
    def set_success(self, value: Union[str, int, float] = None) -> None:
        """Display value with success color."""
        if value is not None:
            self.set_value(value, COLORS.SUCCESS)
        else:
            self._value_label.setStyleSheet(
                f"color: {COLORS.SUCCESS}; "
                f"font-size: {TYPOGRAPHY.FONT_SIZE_XLARGE}pt; "
                f"font-weight: {TYPOGRAPHY.WEIGHT_BOLD};"
            )
    
    def set_error(self, value: Union[str, int, float] = None) -> None:
        """Display value with error color."""
        if value is not None:
            self.set_value(value, COLORS.ERROR)
        else:
            self._value_label.setStyleSheet(
                f"color: {COLORS.ERROR}; "
                f"font-size: {TYPOGRAPHY.FONT_SIZE_XLARGE}pt; "
                f"font-weight: {TYPOGRAPHY.WEIGHT_BOLD};"
            )
    
    def set_warning(self, value: Union[str, int, float] = None) -> None:
        """Display value with warning color."""
        if value is not None:
            self.set_value(value, COLORS.WARNING)
        else:
            self._value_label.setStyleSheet(
                f"color: {COLORS.WARNING}; "
                f"font-size: {TYPOGRAPHY.FONT_SIZE_XLARGE}pt; "
                f"font-weight: {TYPOGRAPHY.WEIGHT_BOLD};"
            )
    
    def reset(self) -> None:
        """Reset to default state."""
        self.set_value("—")
        self._value_label.setStyleSheet(
            f"color: {COLORS.TEXT_PRIMARY}; "
            f"font-size: {TYPOGRAPHY.FONT_SIZE_XLARGE}pt; "
            f"font-weight: {TYPOGRAPHY.WEIGHT_BOLD};"
        )
