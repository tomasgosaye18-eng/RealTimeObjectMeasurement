"""
test_image_converter.py
=======================
Tests for OpenCV <-> Qt image conversion utilities.
"""

import pytest
import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QImage, QPixmap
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
class TestImageConverter:
    """Test ImageConverter utility class."""
    
    def test_convert_color_image_to_qimage(self, qapp):
        """Test converting BGR color image to QImage."""
        from src.gui.utils.image_converter import ImageConverter
        
        # Create test BGR image
        cv_image = np.zeros((100, 100, 3), dtype=np.uint8)
        cv_image[:, :, 2] = 255  # Blue channel
        
        qimage = ImageConverter.cv_to_qimage(cv_image)
        
        assert qimage is not None
        assert not qimage.isNull()
        assert qimage.width() == 100
        assert qimage.height() == 100
    
    def test_convert_grayscale_to_qimage(self, qapp):
        """Test converting grayscale image to QImage."""
        from src.gui.utils.image_converter import ImageConverter
        
        cv_image = np.zeros((100, 100), dtype=np.uint8)
        cv_image[25:75, 25:75] = 255
        
        qimage = ImageConverter.cv_to_qimage(cv_image)
        
        assert qimage is not None
        assert not qimage.isNull()
        assert qimage.width() == 100
        assert qimage.height() == 100
    
    def test_convert_to_qpixmap(self, qapp):
        """Test converting CV image to QPixmap."""
        from src.gui.utils.image_converter import ImageConverter
        
        cv_image = np.ones((50, 50, 3), dtype=np.uint8) * 128
        
        pixmap = ImageConverter.cv_to_qpixmap(cv_image)
        
        assert pixmap is not None
        assert not pixmap.isNull()
        assert pixmap.width() == 50
        assert pixmap.height() == 50
    
    def test_convert_none_returns_none(self, qapp):
        """Test converting None returns None."""
        from src.gui.utils.image_converter import ImageConverter
        
        qimage = ImageConverter.cv_to_qimage(None)
        assert qimage is None
        
        pixmap = ImageConverter.cv_to_qpixmap(None)
        assert pixmap is None
    
    def test_convert_empty_array_returns_none(self, qapp):
        """Test converting empty array returns None."""
        from src.gui.utils.image_converter import ImageConverter
        
        cv_image = np.array([])
        
        qimage = ImageConverter.cv_to_qimage(cv_image)
        assert qimage is None
    
    def test_create_placeholder_qimage(self, qapp):
        """Test creating placeholder image."""
        from src.gui.utils.image_converter import ImageConverter
        
        qimage = ImageConverter.create_placeholder_qimage(200, 150, "Test")
        
        assert qimage is not None
        assert not qimage.isNull()
        assert qimage.width() == 200
        assert qimage.height() == 150
    
    def test_create_placeholder_qpixmap(self, qapp):
        """Test creating placeholder pixmap."""
        from src.gui.utils.image_converter import ImageConverter
        
        pixmap = ImageConverter.create_placeholder_qpixmap(200, 150, "Test")
        
        assert pixmap is not None
        assert not pixmap.isNull()
        assert pixmap.width() == 200
        assert pixmap.height() == 150
    
    def test_convenience_functions(self, qapp):
        """Test convenience wrapper functions."""
        from src.gui.utils.image_converter import convert_cv_to_qimage, convert_cv_to_qpixmap
        
        cv_image = np.zeros((50, 50, 3), dtype=np.uint8)
        
        qimage = convert_cv_to_qimage(cv_image)
        assert qimage is not None
        
        pixmap = convert_cv_to_qpixmap(cv_image)
        assert pixmap is not None
