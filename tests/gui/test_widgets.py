"""
test_widgets.py
===============
Tests for reusable GUI widgets.
"""

import pytest
import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    PYSIDE_AVAILABLE = True
except ImportError:
    PYSIDE_AVAILABLE = False


@pytest.fixture(scope="session")
def qapp():
    """Create QApplication instance."""
    if not PYSIDE_AVAILABLE:
        pytest.skip("PySide6 not available")
    
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    yield app


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 not installed")
class TestImageViewer:
    """Test ImageViewer widget."""
    
    def test_image_viewer_creation(self, qapp, qtbot):
        """Test ImageViewer can be created."""
        from src.gui.widgets.image_viewer import ImageViewer
        
        viewer = ImageViewer()
        qtbot.addWidget(viewer)
        
        assert viewer is not None
        assert not viewer.has_image()
    
    def test_display_cv_image(self, qapp, qtbot):
        """Test displaying an OpenCV image."""
        from src.gui.widgets.image_viewer import ImageViewer
        
        viewer = ImageViewer()
        qtbot.addWidget(viewer)
        
        # Create test image
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        success = viewer.display_cv_image(test_image)
        assert success
        assert viewer.has_image()
    
    def test_clear_image(self, qapp, qtbot):
        """Test clearing the displayed image."""
        from src.gui.widgets.image_viewer import ImageViewer
        
        viewer = ImageViewer()
        qtbot.addWidget(viewer)
        
        test_image = np.zeros((100, 100, 3), dtype=np.uint8)
        viewer.display_cv_image(test_image)
        
        viewer.clear()
        assert not viewer.has_image()


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 not installed")
class TestMetricCard:
    """Test MetricCard widget."""
    
    def test_metric_card_creation(self, qapp, qtbot):
        """Test MetricCard can be created."""
        from src.gui.widgets.metric_card import MetricCard
        
        card = MetricCard("Test Metric", "123", "units")
        qtbot.addWidget(card)
        
        assert card is not None
    
    def test_set_value(self, qapp, qtbot):
        """Test updating metric value."""
        from src.gui.widgets.metric_card import MetricCard
        
        card = MetricCard("Test", "0")
        qtbot.addWidget(card)
        
        card.set_value("42")
        assert card.get_value() == "42"
    
    def test_reset(self, qapp, qtbot):
        """Test resetting metric."""
        from src.gui.widgets.metric_card import MetricCard
        
        card = MetricCard("Test", "100")
        qtbot.addWidget(card)
        
        card.reset()
        assert card.get_value() == "—"


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 not installed")
class TestStatusIndicator:
    """Test StatusIndicator widget."""
    
    def test_status_indicator_creation(self, qapp, qtbot):
        """Test StatusIndicator can be created."""
        from src.gui.widgets.status_indicator import StatusIndicator, IndicatorStatus
        
        indicator = StatusIndicator("Test", IndicatorStatus.SUCCESS)
        qtbot.addWidget(indicator)
        
        assert indicator is not None
    
    def test_set_status(self, qapp, qtbot):
        """Test changing status."""
        from src.gui.widgets.status_indicator import StatusIndicator, IndicatorStatus
        
        indicator = StatusIndicator("Test", IndicatorStatus.INACTIVE)
        qtbot.addWidget(indicator)
        
        indicator.set_status(IndicatorStatus.SUCCESS, "New Label")
        assert indicator.get_status() == IndicatorStatus.SUCCESS
        assert indicator.get_label() == "New Label"


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 not installed")
class TestSidebar:
    """Test Sidebar widget."""
    
    def test_sidebar_creation(self, qapp, qtbot):
        """Test Sidebar can be created."""
        from src.gui.widgets.sidebar import SidebarWidget
        
        sidebar = SidebarWidget()
        qtbot.addWidget(sidebar)
        
        assert sidebar is not None
    
    def test_set_active_page(self, qapp, qtbot):
        """Test setting active page."""
        from src.gui.widgets.sidebar import SidebarWidget
        
        sidebar = SidebarWidget()
        qtbot.addWidget(sidebar)
        
        sidebar.set_active_page("settings")
        assert sidebar._current_page == "settings"
        assert sidebar._buttons["settings"].isChecked()
    
    def test_page_change_signal(self, qapp, qtbot):
        """Test page change signal is emitted."""
        from src.gui.widgets.sidebar import SidebarWidget
        
        sidebar = SidebarWidget()
        qtbot.addWidget(sidebar)
        
        with qtbot.waitSignal(sidebar.page_changed, timeout=1000) as blocker:
            sidebar._buttons["settings"].click()
        
        assert blocker.args == ["settings"]
