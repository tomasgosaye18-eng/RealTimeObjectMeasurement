"""
test_app_controller.py
======================
Tests for the application controller.
"""

import pytest
import sys
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from PySide6.QtWidgets import QApplication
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
class TestAppController:
    """Test AppController functionality."""
    
    def test_controller_creation(self, qapp):
        """Test controller can be created."""
        from src.gui.app_controller import AppController
        
        controller = AppController()
        assert controller is not None
        assert controller.state is not None
    
    def test_initial_state(self, qapp):
        """Test initial application state."""
        from src.gui.app_controller import AppController
        
        controller = AppController()
        
        assert not controller.state.camera_connected
        assert controller.state.detection_method == "contour"
        assert controller.state.total_objects_detected == 0
    
    def test_calibration_engine_access(self, qapp):
        """Test accessing calibration engine."""
        from src.gui.app_controller import AppController
        
        controller = AppController()
        engine = controller.get_calibration_engine()
        
        assert engine is not None
    
    def test_preprocessing_engine_access(self, qapp):
        """Test accessing preprocessing engine."""
        from src.gui.app_controller import AppController
        
        controller = AppController()
        engine = controller.get_preprocessing_engine()
        
        assert engine is not None
    
    def test_preprocess_image(self, qapp):
        """Test image preprocessing."""
        from src.gui.app_controller import AppController
        
        controller = AppController()
        
        # Create test image
        test_image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        
        result = controller.preprocess_image(test_image)
        
        assert result is not None
        assert result.shape[0] == 100
        assert result.shape[1] == 100
    
    def test_state_summary(self, qapp):
        """Test getting state summary."""
        from src.gui.app_controller import AppController
        
        controller = AppController()
        summary = controller.get_state_summary()
        
        assert isinstance(summary, dict)
        assert "camera_connected" in summary
        assert "detection_method" in summary
        assert "calibration_active" in summary
    
    def test_is_calibrated(self, qapp):
        """Test calibration status check."""
        from src.gui.app_controller import AppController
        
        controller = AppController()
        
        # AppController may auto-load a saved calibration profile
        # So we explicitly clear it first to test the initial state
        controller.clear_calibration()
        
        # Now should not be calibrated
        assert not controller.is_calibrated()
    
    def test_shutdown(self, qapp):
        """Test controller shutdown."""
        from src.gui.app_controller import AppController
        
        controller = AppController()
        
        # Should not raise exception
        controller.shutdown()


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 not installed")
class TestAppState:
    """Test AppState class."""
    
    def test_state_creation(self, qapp):
        """Test AppState can be created."""
        from src.gui.app_controller import AppState
        
        state = AppState()
        
        assert state.camera_connected == False
        assert state.camera_index == 0
        assert state.detection_method == "contour"
        assert state.total_objects_detected == 0
