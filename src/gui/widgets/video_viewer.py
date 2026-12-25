"""
video_viewer.py
===============
Video viewer widget extending ImageViewer with live feed display support.
"""

import numpy as np
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton
from PySide6.QtCore import Qt, Signal
from typing import Optional

from .image_viewer import ImageViewer
from ..styles.colors import COLORS
from ..styles.theme import DIMENSIONS, SPACING


class VideoViewer(QWidget):
    """
    Video viewer widget with live frame display and overlay support.
    
    Extends image viewing with:
    - Frame rate display overlay
    - Detection count overlay
    - Processing status display
    - Smooth frame updates
    """
    
    # Signals
    freeze_requested = Signal()
    unfreeze_requested = Signal()
    
    def __init__(self, parent: Optional[QWidget] = None):
        """
        Initialize video viewer.
        
        Parameters
        ----------
        parent : Optional[QWidget]
            Parent widget
        """
        super().__init__(parent)
        
        self._frozen = False
        self._fps = 0.0
        self._frame_count = 0
        self._detection_count = 0
        
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        """Setup UI components."""
        layout = QVBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Main image viewer
        self._image_viewer = ImageViewer()
        layout.addWidget(self._image_viewer)
        
        # Overlay info bar
        info_bar = self._create_info_bar()
        layout.addWidget(info_bar)
    
    def _create_info_bar(self) -> QWidget:
        """Create the bottom info bar."""
        bar = QWidget()
        bar.setObjectName("videoInfoBar")
        bar.setFixedHeight(28)
        self._info_bar = bar
        self._do_bar_style()
        
        bar_layout = QHBoxLayout(bar)
        bar_layout.setSpacing(0)
        bar_layout.setContentsMargins(8, 2, 8, 2)
        
        # FPS label
        self._fps_label = QLabel("FPS: —")
        bar_layout.addWidget(self._fps_label)
        
        # Separator
        self._sep1 = QLabel("|")
        bar_layout.addWidget(self._sep1)
        
        # Frame count
        self._frame_label = QLabel("Frame: 0")
        bar_layout.addWidget(self._frame_label)
        
        # Separator
        self._sep2 = QLabel("|")
        bar_layout.addWidget(self._sep2)
        
        # Detection count
        self._detection_label = QLabel("Objects: —")
        bar_layout.addWidget(self._detection_label)
        
        bar_layout.addStretch()
        
        # Status label
        self._status_label = QLabel("Waiting for camera...")
        bar_layout.addWidget(self._status_label)
        
        self._do_sep_style()
        
        return bar

    def _do_bar_style(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        self._info_bar.setStyleSheet(f"""
            QWidget#videoInfoBar {{
                background: {C.BACKGROUND_MEDIUM};
                border-top: 1px solid {C.BORDER_SUBTLE};
            }}
            QLabel {{
                color: {C.TEXT_SECONDARY};
                font-size: 9pt;
                padding: 0 8px;
            }}
        """)

    def _do_sep_style(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        style = f"color: {C.BORDER_MEDIUM};"
        for sep in (self._sep1, self._sep2):
            sep.setStyleSheet(style)

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_bar_style()
        self._do_sep_style()
    
    def display_frame(
        self,
        frame: np.ndarray,
        fps: float = 0.0,
        detection_count: Optional[int] = None,
        status: str = ""
    ) -> bool:
        """
        Display a camera frame with overlay information.
        
        Parameters
        ----------
        frame : np.ndarray
            OpenCV frame to display
        fps : float
            Current frames per second
        detection_count : Optional[int]
            Number of detected objects
        status : str
            Processing status text
            
        Returns
        -------
        bool
            True if displayed successfully
        """
        if self._frozen:
            return True
        
        success = self._image_viewer.display_cv_image(frame)
        
        if success:
            self._frame_count += 1
            
            if fps > 0:
                self._fps = fps
                self._fps_label.setText(f"FPS: {fps:.1f}")
            
            self._frame_label.setText(f"Frame: {self._frame_count}")
            
            if detection_count is not None:
                self._detection_count = detection_count
                self._detection_label.setText(f"Objects: {detection_count}")
            
            if status:
                self._status_label.setText(status)
        
        return success
    
    def clear(self) -> None:
        """Clear the video display."""
        self._image_viewer.clear()
        self._fps_label.setText("FPS: —")
        self._frame_label.setText("Frame: 0")
        self._detection_label.setText("Objects: —")
        self._status_label.setText("No camera")
        self._frame_count = 0
        self._fps = 0.0
        self._detection_count = 0
    
    def set_status(self, status: str) -> None:
        """Update status display."""
        self._status_label.setText(status)

    def update_detection_count(self, count: int) -> None:
        """Update the detection counter label without repainting the frame."""
        self._detection_count = count
        self._detection_label.setText(f"Objects: {count}")
    
    def freeze(self) -> None:
        """Freeze the display (no new frames)."""
        self._frozen = True
        self._status_label.setText("Paused")
    
    def unfreeze(self) -> None:
        """Resume display updates."""
        self._frozen = False
        self._status_label.setText("Live")
    
    def is_frozen(self) -> bool:
        """Check if display is frozen."""
        return self._frozen
    
    def get_image_viewer(self) -> ImageViewer:
        """Access the underlying image viewer."""
        return self._image_viewer
