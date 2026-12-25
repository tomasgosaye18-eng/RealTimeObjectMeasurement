"""
test_main_window.py
===================
Tests for the main window and navigation.
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Qt imports
pytest_plugins = ["pytest-qt"]

try:
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    PYSIDE_AVAILABLE = True
except ImportError:
    PYSIDE_AVAILABLE = False


@pytest.fixture(scope="session")
def qapp():
    """Create QApplication instance for all GUI tests."""
    if not PYSIDE_AVAILABLE:
        pytest.skip("PySide6 not available")
    
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 not installed")
class TestMainWindow:
    """Test suite for MainWindow."""
    
    def test_main_window_creation(self, qapp, qtbot):
        """Test that main window can be created."""
        from src.gui.main_window import MainWindow
        
        window = MainWindow()
        qtbot.addWidget(window)
        
        assert window is not None
        assert window.windowTitle() == "Real-Time Object Detection and Measurement"
    
    def test_main_window_has_sidebar(self, qapp, qtbot):
        """Test sidebar exists."""
        from src.gui.main_window import MainWindow
        
        window = MainWindow()
        qtbot.addWidget(window)
        
        assert hasattr(window, '_sidebar')
        assert window._sidebar is not None
    
    def test_main_window_has_topbar(self, qapp, qtbot):
        """Test topbar exists."""
        from src.gui.main_window import MainWindow
        
        window = MainWindow()
        qtbot.addWidget(window)
        
        assert hasattr(window, '_topbar')
        assert window._topbar is not None
    
    def test_main_window_has_pages(self, qapp, qtbot):
        """Test all pages are created."""
        from src.gui.main_window import MainWindow
        
        window = MainWindow()
        qtbot.addWidget(window)
        
        expected_pages = [
            "dashboard", "live_detection", "image_processing",
            "object_detection", "measurement", "calibration",
            "comparison", "settings"
        ]
        
        for page_id in expected_pages:
            assert page_id in window._pages
    
    def test_navigation(self, qapp, qtbot):
        """Test page navigation works."""
        from src.gui.main_window import MainWindow
        
        window = MainWindow()
        qtbot.addWidget(window)
        
        # Navigate to settings
        window._navigate_to("settings")
        assert window._page_stack.currentWidget() == window._pages["settings"]["widget"]
        
        # Navigate back to dashboard
        window._navigate_to("dashboard")
        assert window._page_stack.currentWidget() == window._pages["dashboard"]["widget"]
    
    def test_sidebar_navigation_signal(self, qapp, qtbot):
        """Test sidebar emits navigation signal."""
        from src.gui.main_window import MainWindow
        
        window = MainWindow()
        qtbot.addWidget(window)
        
        with qtbot.waitSignal(window._sidebar.page_changed, timeout=1000):
            # Simulate clicking settings button
            window._sidebar._buttons["settings"].click()
        
        # Verify navigation occurred
        assert window._page_stack.currentWidget() == window._pages["settings"]["widget"]
    
    def test_controller_exists(self, qapp, qtbot):
        """Test app controller is initialized."""
        from src.gui.main_window import MainWindow
        
        window = MainWindow()
        qtbot.addWidget(window)
        
        assert hasattr(window, '_controller')
        assert window._controller is not None
    
    def test_window_minimum_size(self, qapp, qtbot):
        """Test window has appropriate minimum size."""
        from src.gui.main_window import MainWindow
        
        window = MainWindow()
        qtbot.addWidget(window)
        
        min_size = window.minimumSize()
        assert min_size.width() >= 1000
        assert min_size.height() >= 600
