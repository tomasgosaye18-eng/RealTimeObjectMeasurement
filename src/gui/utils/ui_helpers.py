"""
ui_helpers.py
=============
UI helper functions for creating widgets, layouts, and common UI patterns.
"""

from PySide6.QtWidgets import (
    QWidget, QLabel, QPushButton, QHBoxLayout, QVBoxLayout,
    QFrame, QSizePolicy, QSpacerItem, QLayout
)
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QFont
from typing import Optional, List, Tuple


class UIHelpers:
    """Static UI helper methods."""
    
    @staticmethod
    def create_label(
        text: str = "",
        style_class: Optional[str] = None,
        word_wrap: bool = False,
        alignment: Qt.AlignmentFlag = Qt.AlignLeft | Qt.AlignVCenter,
        **kwargs
    ) -> QLabel:
        """
        Create a styled QLabel.
        
        Parameters
        ----------
        text : str
            Label text
        style_class : Optional[str]
            CSS class name ("title", "heading", "secondary", etc.)
        word_wrap : bool
            Enable word wrapping
        alignment : Qt.AlignmentFlag
            Text alignment
        **kwargs
            Additional attributes
            
        Returns
        -------
        QLabel
        """
        label = QLabel(text)
        
        if style_class:
            label.setProperty("class", style_class)
        
        label.setWordWrap(word_wrap)
        label.setAlignment(alignment)
        
        for key, value in kwargs.items():
            if hasattr(label, f"set{key.capitalize()}"):
                getattr(label, f"set{key.capitalize()}")(value)
        
        return label
    
    @staticmethod
    def create_button(
        text: str,
        style_class: Optional[str] = None,
        icon: Optional[QIcon] = None,
        min_width: Optional[int] = None,
        **kwargs
    ) -> QPushButton:
        """
        Create a styled QPushButton.
        
        Parameters
        ----------
        text : str
            Button text
        style_class : Optional[str]
            CSS class ("primary", "success", "danger", etc.)
        icon : Optional[QIcon]
            Button icon
        min_width : Optional[int]
            Minimum button width
        **kwargs
            Additional attributes
            
        Returns
        -------
        QPushButton
        """
        button = QPushButton(text)
        
        if style_class:
            button.setProperty("class", style_class)
            button.style().unpolish(button)
            button.style().polish(button)
        
        if icon:
            button.setIcon(icon)
        
        if min_width:
            button.setMinimumWidth(min_width)
        
        for key, value in kwargs.items():
            if hasattr(button, f"set{key.capitalize()}"):
                getattr(button, f"set{key.capitalize()}")(value)
        
        return button
    
    @staticmethod
    def create_separator(
        orientation: Qt.Orientation = Qt.Horizontal
    ) -> QFrame:
        """
        Create a visual separator line.
        
        Parameters
        ----------
        orientation : Qt.Orientation
            Horizontal or vertical
            
        Returns
        -------
        QFrame
        """
        separator = QFrame()
        
        if orientation == Qt.Horizontal:
            separator.setFrameShape(QFrame.HLine)
            separator.setFixedHeight(1)
        else:
            separator.setFrameShape(QFrame.VLine)
            separator.setFixedWidth(1)
        
        separator.setFrameShadow(QFrame.Plain)
        return separator
    
    @staticmethod
    def create_spacer(
        width: int = 0,
        height: int = 0,
        h_policy: QSizePolicy.Policy = QSizePolicy.Expanding,
        v_policy: QSizePolicy.Policy = QSizePolicy.Minimum
    ) -> QSpacerItem:
        """
        Create a spacer item for layouts.
        
        Parameters
        ----------
        width : int
            Minimum width
        height : int
            Minimum height
        h_policy : QSizePolicy.Policy
            Horizontal size policy
        v_policy : QSizePolicy.Policy
            Vertical size policy
            
        Returns
        -------
        QSpacerItem
        """
        return QSpacerItem(width, height, h_policy, v_policy)
    
    @staticmethod
    def create_h_layout(
        spacing: int = 8,
        margins: Tuple[int, int, int, int] = (0, 0, 0, 0)
    ) -> QHBoxLayout:
        """
        Create a horizontal box layout.
        
        Parameters
        ----------
        spacing : int
            Layout spacing
        margins : Tuple[int, int, int, int]
            Left, top, right, bottom margins
            
        Returns
        -------
        QHBoxLayout
        """
        layout = QHBoxLayout()
        layout.setSpacing(spacing)
        layout.setContentsMargins(*margins)
        return layout
    
    @staticmethod
    def create_v_layout(
        spacing: int = 8,
        margins: Tuple[int, int, int, int] = (0, 0, 0, 0)
    ) -> QVBoxLayout:
        """
        Create a vertical box layout.
        
        Parameters
        ----------
        spacing : int
            Layout spacing
        margins : Tuple[int, int, int, int]
            Left, top, right, bottom margins
            
        Returns
        -------
        QVBoxLayout
        """
        layout = QVBoxLayout()
        layout.setSpacing(spacing)
        layout.setContentsMargins(*margins)
        return layout
    
    @staticmethod
    def clear_layout(layout: QLayout) -> None:
        """
        Clear all widgets from a layout.
        
        Parameters
        ----------
        layout : QLayout
            Layout to clear
        """
        if layout is None:
            return
        
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            
            if widget:
                widget.deleteLater()
            else:
                nested_layout = item.layout()
                if nested_layout:
                    UIHelpers.clear_layout(nested_layout)
    
    @staticmethod
    def set_font(
        widget: QWidget,
        size: Optional[int] = None,
        weight: Optional[int] = None,
        bold: Optional[bool] = None,
        italic: Optional[bool] = None
    ) -> None:
        """
        Modify widget font properties.
        
        Parameters
        ----------
        widget : QWidget
            Target widget
        size : Optional[int]
            Font size in points
        weight : Optional[int]
            Font weight (QFont.Weight)
        bold : Optional[bool]
            Bold font
        italic : Optional[bool]
            Italic font
        """
        font = widget.font()
        
        if size is not None:
            font.setPointSize(size)
        
        if weight is not None:
            font.setWeight(weight)
        
        if bold is not None:
            font.setBold(bold)
        
        if italic is not None:
            font.setItalic(italic)
        
        widget.setFont(font)
    
    @staticmethod
    def create_card_widget(parent=None) -> QFrame:
        """Create a card-style container widget (theme-aware)."""
        from ..styles.theme import DIMENSIONS, SPACING
        card = QFrame(parent)
        card.setFrameShape(QFrame.StyledPanel)
        card.setObjectName("card")
        # No inline stylesheet — colors come from the global QSS
        # so they automatically follow theme switches.
        return card
    
    @staticmethod
    def format_number(value: float, precision: int = 2) -> str:
        """
        Format a number with consistent precision.
        
        Parameters
        ----------
        value : float
            Number to format
        precision : int
            Decimal places
            
        Returns
        -------
        str
            Formatted number string
        """
        return f"{value:.{precision}f}"
    
    @staticmethod
    def format_duration(milliseconds: float) -> str:
        """
        Format duration in human-readable form.
        
        Parameters
        ----------
        milliseconds : float
            Duration in milliseconds
            
        Returns
        -------
        str
            Formatted duration ("123 ms" or "1.23 s")
        """
        if milliseconds < 1000:
            return f"{milliseconds:.0f} ms"
        else:
            return f"{milliseconds / 1000:.2f} s"
    
    @staticmethod
    def truncate_text(text: str, max_length: int, suffix: str = "...") -> str:
        """
        Truncate text to maximum length with suffix.
        
        Parameters
        ----------
        text : str
            Text to truncate
        max_length : int
            Maximum length including suffix
        suffix : str
            Truncation indicator
            
        Returns
        -------
        str
            Truncated text
        """
        if len(text) <= max_length:
            return text
        
        return text[:max_length - len(suffix)] + suffix
