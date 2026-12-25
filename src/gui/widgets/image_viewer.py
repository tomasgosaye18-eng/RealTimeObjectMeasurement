"""
image_viewer.py
===============
Image viewer widget for displaying OpenCV images with zoom and fit options.
"""

import numpy as np
from PySide6.QtWidgets import QLabel, QScrollArea, QWidget, QVBoxLayout
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QPixmap, QImage
from typing import Optional

from ..utils.image_converter import ImageConverter
from ..styles.colors import COLORS


class ImageViewer(QScrollArea):
    """
    Image viewer widget with OpenCV image display support.
    
    Features:
    - Display OpenCV numpy arrays
    - Automatic aspect ratio preservation
    - Fit-to-window mode
    - Grayscale and color image support
    - Placeholder for empty state
    """
    
    def __init__(self, parent: Optional[QWidget] = None):
        """
        Initialize image viewer.
        
        Parameters
        ----------
        parent : Optional[QWidget]
            Parent widget
        """
        super().__init__(parent)
        
        self._current_pixmap: Optional[QPixmap] = None
        self._fit_to_window = True
        self._zoom_factor = 1.0
        
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        """Setup UI components."""
        # Image label
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignCenter)
        self._image_label.setScaledContents(False)
        
        # Set default styling
        self._do_label_style()
        
        # Scroll area configuration
        self.setWidget(self._image_label)
        self.setWidgetResizable(True)
        self.setAlignment(Qt.AlignCenter)
        self._do_scroll_style()

    def _do_label_style(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        self._image_label.setStyleSheet(f"""
            QLabel {{
                background: {C.BACKGROUND_DARK};
                border: 1px solid {C.BORDER_SUBTLE};
                color: {C.TEXT_SECONDARY};
            }}
        """)

    def _do_scroll_style(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        self.setStyleSheet(f"""
            QScrollArea {{
                background: {C.BACKGROUND_DARK};
                border: none;
            }}
        """)

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_label_style()
        self._do_scroll_style()
        
        # Show placeholder
        self._show_placeholder()
    
    def _show_placeholder(self, message: str = "No image") -> None:
        """
        Show placeholder text.
        
        Parameters
        ----------
        message : str
            Placeholder message
        """
        self._image_label.setText(message)
        self._image_label.setPixmap(QPixmap())
        self._current_pixmap = None
    
    def display_cv_image(self, cv_image: np.ndarray) -> bool:
        """
        Display an OpenCV image.
        
        Parameters
        ----------
        cv_image : np.ndarray
            OpenCV image (BGR or grayscale)
            
        Returns
        -------
        bool
            True if displayed successfully
        """
        if cv_image is None or cv_image.size == 0:
            self._show_placeholder("Invalid image")
            return False
        
        # Convert to QPixmap
        pixmap = ImageConverter.cv_to_qpixmap(cv_image)
        
        if pixmap is None:
            self._show_placeholder("Conversion failed")
            return False
        
        self._current_pixmap = pixmap
        self._update_display()
        return True
    
    def display_qpixmap(self, pixmap: QPixmap) -> bool:
        """
        Display a QPixmap directly.
        
        Parameters
        ----------
        pixmap : QPixmap
            Qt pixmap
            
        Returns
        -------
        bool
            True if displayed successfully
        """
        if pixmap is None or pixmap.isNull():
            self._show_placeholder("Invalid pixmap")
            return False
        
        self._current_pixmap = pixmap
        self._update_display()
        return True
    
    def _update_display(self) -> None:
        """Update the display with current pixmap and zoom settings."""
        if self._current_pixmap is None:
            self._show_placeholder()
            return
        
        self._image_label.setText("")
        
        if self._fit_to_window:
            # Scale to fit viewer size while maintaining aspect ratio
            scaled = self._current_pixmap.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self._image_label.setPixmap(scaled)
        else:
            # Apply zoom factor
            size = self._current_pixmap.size() * self._zoom_factor
            scaled = self._current_pixmap.scaled(
                size,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self._image_label.setPixmap(scaled)
        
        self._image_label.adjustSize()
    
    def clear(self) -> None:
        """Clear the displayed image."""
        self._show_placeholder()
    
    def set_fit_to_window(self, fit: bool) -> None:
        """
        Enable/disable fit-to-window mode.
        
        Parameters
        ----------
        fit : bool
            True to fit image to window
        """
        self._fit_to_window = fit
        self._update_display()
    
    def get_fit_to_window(self) -> bool:
        """Check if fit-to-window is enabled."""
        return self._fit_to_window
    
    def set_zoom_factor(self, factor: float) -> None:
        """
        Set zoom factor (only applies when fit-to-window is disabled).
        
        Parameters
        ----------
        factor : float
            Zoom factor (1.0 = 100%)
        """
        self._zoom_factor = max(0.1, min(factor, 5.0))  # Clamp 0.1x - 5x
        if not self._fit_to_window:
            self._update_display()
    
    def get_zoom_factor(self) -> float:
        """Get current zoom factor."""
        return self._zoom_factor
    
    def zoom_in(self) -> None:
        """Zoom in by 10%."""
        self.set_zoom_factor(self._zoom_factor * 1.1)
    
    def zoom_out(self) -> None:
        """Zoom out by 10%."""
        self.set_zoom_factor(self._zoom_factor / 1.1)
    
    def reset_zoom(self) -> None:
        """Reset zoom to 100%."""
        self.set_zoom_factor(1.0)
    
    def has_image(self) -> bool:
        """Check if an image is currently displayed."""
        return self._current_pixmap is not None
    
    def get_current_pixmap(self) -> Optional[QPixmap]:
        """Get the currently displayed pixmap."""
        return self._current_pixmap
    
    def resizeEvent(self, event) -> None:
        """Handle resize events."""
        super().resizeEvent(event)
        if self._fit_to_window:
            self._update_display()
