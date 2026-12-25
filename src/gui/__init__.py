"""
src.gui
=======
Phase 9 Desktop Application — Professional PySide6 GUI

This module provides a modern desktop interface that integrates all
Phase 1-8 computer vision functionality into a cohesive application.

Main Components
---------------
- MainWindow: Primary application window with sidebar navigation
- AppController: Coordinates GUI actions with CV engines
- Pages: Dashboard, Live Detection, Image Processing, Detection, 
         Measurement, Calibration, Comparison, Settings
- Workers: Background processing for camera, video, detection, measurement
- Widgets: Reusable UI components (viewers, panels, cards, controls)
- Styles: Professional dark theme and styling

Entry Point
-----------
Run the application:
    python -m src.gui.main
"""

__all__ = [
    "MainWindow",
    "AppController",
]

# Import main classes when needed
# (Actual imports happen at runtime to avoid circular dependencies)
