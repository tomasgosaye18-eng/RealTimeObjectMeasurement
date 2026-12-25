"""
test_workers.py
===============
Tests for background workers with mocked hardware.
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
    from PySide6.QtCore import QThread, QTimer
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
class TestCameraWorker:
    """Test CameraWorker with mocked camera."""
    
    def test_worker_creation(self, qapp):
        """Test CameraWorker can be created."""
        from src.gui.workers.camera_worker import CameraWorker
        
        worker = CameraWorker(camera_index=0)
        
        assert worker is not None
        assert worker._camera_index == 0
        assert not worker._running
    
    def test_worker_stop_signal(self, qapp):
        """Test worker stop method sets flag."""
        from src.gui.workers.camera_worker import CameraWorker
        
        worker = CameraWorker(camera_index=0)
        worker._running = True
        worker.stop()
        
        assert not worker._running
    
    def test_worker_emits_error_on_bad_camera(self, qapp, qtbot):
        """Test worker emits error when camera unavailable."""
        from src.gui.workers.camera_worker import CameraWorker
        
        # Use an invalid camera index
        worker = CameraWorker(camera_index=99)
        # Note: Workers are QObject, not QWidget, so we don't add them to qtbot
        
        errors = []
        worker.error_occurred.connect(lambda e: errors.append(e))
        
        # Run directly (synchronously for testing)
        # Mock the CameraManager to raise an error
        from src.camera.exceptions import CameraInitializationError
        
        with patch("src.gui.workers.camera_worker.CameraManager") as MockCam:
            MockCam.return_value.open_camera.side_effect = CameraInitializationError(
                "No camera device at index 99"
            )
            worker.run()
        
        # Should have emitted an error
        assert len(errors) > 0


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 not installed")
class TestImageProcessingWorker:
    """Test ImageProcessingWorker."""
    
    def test_worker_creation(self, qapp):
        """Test ImageProcessingWorker can be created."""
        from src.gui.workers.image_processing_worker import ImageProcessingWorker
        
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        worker = ImageProcessingWorker(image=image)
        
        assert worker is not None
    
    def test_worker_processes_image(self, qapp, qtbot):
        """Test worker processes image successfully."""
        from src.gui.workers.image_processing_worker import ImageProcessingWorker
        
        image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        worker = ImageProcessingWorker(
            image=image,
            apply_preprocessing=True,
            apply_segmentation=False
        )
        
        results = []
        worker.processing_complete.connect(lambda img, meta: results.append((img, meta)))
        
        worker.run()
        
        assert len(results) == 1
        processed_img, metadata = results[0]
        assert processed_img is not None
    
    def test_worker_emits_finished(self, qapp, qtbot):
        """Test worker emits finished signal."""
        from src.gui.workers.image_processing_worker import ImageProcessingWorker
        
        image = np.zeros((50, 50, 3), dtype=np.uint8)
        worker = ImageProcessingWorker(image=image)
        
        finished_called = []
        worker.finished.connect(lambda: finished_called.append(True))
        
        worker.run()
        
        assert len(finished_called) == 1


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 not installed")
class TestDetectionWorker:
    """Test DetectionWorker."""
    
    def test_worker_creation(self, qapp):
        """Test DetectionWorker can be created."""
        from src.gui.workers.detection_worker import DetectionWorker
        
        image = np.zeros((100, 100), dtype=np.uint8)
        worker = DetectionWorker(image=image, method="contour")
        
        assert worker is not None
    
    def test_contour_detection(self, qapp, qtbot):
        """Test contour detection produces results."""
        from src.gui.workers.detection_worker import DetectionWorker
        from src.detection import DetectionResult
        
        # Create a binary mask with known objects
        mask = np.zeros((200, 200), dtype=np.uint8)
        # Draw a filled rectangle
        mask[50:100, 50:100] = 255
        
        worker = DetectionWorker(image=mask, method="contour")
        
        results = []
        worker.detection_complete.connect(lambda r: results.append(r))
        
        worker.run()
        
        assert len(results) == 1
        result = results[0]
        assert hasattr(result, 'object_count')


@pytest.mark.skipif(not PYSIDE_AVAILABLE, reason="PySide6 not installed")
class TestMeasurementWorker:
    """Test MeasurementWorker with mocked calibration."""
    
    def test_worker_creation(self, qapp):
        """Test MeasurementWorker can be created."""
        from src.gui.workers.measurement_worker import MeasurementWorker
        from src.calibration import CalibrationEngine
        
        # Build a minimal calibration profile
        engine = CalibrationEngine()
        profile = engine.calibrate_scale(
            known_length=10.0, pixel_length=500.0, unit="cm"
        )
        
        # Create a minimal DetectionResult-like object via real detection
        import numpy as np
        from src.detection import ContourDetector
        
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[50:100, 50:100] = 255
        
        detector = ContourDetector()
        det_result = detector.detect(mask)
        
        worker = MeasurementWorker(
            detection_result=det_result,
            calibration_profile=profile
        )
        
        assert worker is not None
    
    def test_measurement_produces_results(self, qapp, qtbot):
        """Test measurement worker produces measurement results."""
        from src.gui.workers.measurement_worker import MeasurementWorker
        from src.calibration import CalibrationEngine
        from src.detection import ContourDetector
        from src.measurement import MeasurementResult
        
        engine = CalibrationEngine()
        profile = engine.calibrate_scale(
            known_length=10.0, pixel_length=500.0, unit="cm"
        )
        
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[50:100, 50:100] = 255
        
        det_result = ContourDetector().detect(mask)
        
        worker = MeasurementWorker(
            detection_result=det_result,
            calibration_profile=profile
        )
        
        results = []
        worker.measurement_complete.connect(lambda r: results.append(r))
        
        worker.run()
        
        assert len(results) == 1
        meas_result = results[0]
        assert hasattr(meas_result, 'measurements')
