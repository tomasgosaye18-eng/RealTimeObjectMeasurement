"""
image_converter.py
==================
OpenCV to Qt image conversion utilities.

Handles conversion between:
- OpenCV numpy arrays (BGR/RGB/Grayscale)
- Qt QImage
- Qt QPixmap

Properly manages:
- Color space conversion (BGR → RGB)
- Memory alignment
- Different image formats
"""

import numpy as np
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import Qt
from typing import Optional


class ImageConverter:
    """Static converter for OpenCV to Qt image conversions."""
    
    @staticmethod
    def cv_to_qimage(cv_image: np.ndarray) -> Optional[QImage]:
        """
        Convert OpenCV image (numpy array) to QImage.
        
        Parameters
        ----------
        cv_image : np.ndarray
            OpenCV image (BGR, RGB, or grayscale)
            
        Returns
        -------
        Optional[QImage]
            Qt QImage or None if conversion fails
        """
        if cv_image is None or cv_image.size == 0:
            return None
        
        try:
            height, width = cv_image.shape[:2]
            
            # Grayscale image
            if len(cv_image.shape) == 2:
                bytes_per_line = width
                return QImage(
                    cv_image.data,
                    width,
                    height,
                    bytes_per_line,
                    QImage.Format_Grayscale8
                )
            
            # Color image
            elif len(cv_image.shape) == 3:
                channels = cv_image.shape[2]
                
                if channels == 3:
                    # BGR → RGB conversion
                    rgb_image = cv_image[:, :, ::-1].copy()
                    bytes_per_line = 3 * width
                    return QImage(
                        rgb_image.data,
                        width,
                        height,
                        bytes_per_line,
                        QImage.Format_RGB888
                    )
                
                elif channels == 4:
                    # BGRA → RGBA conversion
                    rgba_image = cv_image.copy()
                    rgba_image[:, :, [0, 2]] = rgba_image[:, :, [2, 0]]
                    bytes_per_line = 4 * width
                    return QImage(
                        rgba_image.data,
                        width,
                        height,
                        bytes_per_line,
                        QImage.Format_RGBA8888
                    )
            
            return None
            
        except Exception as e:
            print(f"Error converting cv image to QImage: {e}")
            return None
    
    @staticmethod
    def cv_to_qpixmap(cv_image: np.ndarray) -> Optional[QPixmap]:
        """
        Convert OpenCV image to QPixmap.
        
        Parameters
        ----------
        cv_image : np.ndarray
            OpenCV image
            
        Returns
        -------
        Optional[QPixmap]
            Qt QPixmap or None if conversion fails
        """
        qimage = ImageConverter.cv_to_qimage(cv_image)
        if qimage is None:
            return None
        
        return QPixmap.fromImage(qimage)
    
    @staticmethod
    def qimage_to_cv(qimage: QImage) -> Optional[np.ndarray]:
        """
        Convert QImage to OpenCV image.
        
        Parameters
        ----------
        qimage : QImage
            Qt QImage
            
        Returns
        -------
        Optional[np.ndarray]
            OpenCV image (BGR format) or None if conversion fails
        """
        if qimage is None or qimage.isNull():
            return None
        
        try:
            width = qimage.width()
            height = qimage.height()
            
            # Convert to RGB format
            qimage = qimage.convertToFormat(QImage.Format_RGB888)
            
            # Get raw data
            ptr = qimage.constBits()
            arr = np.array(ptr).reshape(height, width, 3)
            
            # RGB → BGR conversion
            bgr_image = arr[:, :, ::-1].copy()
            
            return bgr_image
            
        except Exception as e:
            print(f"Error converting QImage to cv image: {e}")
            return None
    
    @staticmethod
    def create_placeholder_qimage(width: int, height: int, text: str = "") -> QImage:
        """
        Create a placeholder QImage with optional text.
        
        Parameters
        ----------
        width : int
            Image width
        height : int
            Image height
        text : str, optional
            Text to display on placeholder
            
        Returns
        -------
        QImage
            Placeholder image
        """
        from PySide6.QtGui import QPainter, QFont
        from ..styles.colors import COLORS
        
        image = QImage(width, height, QImage.Format_RGB888)
        image.fill(Qt.black)
        
        if text:
            painter = QPainter(image)
            painter.setPen(Qt.white)
            font = QFont("Arial", 12)
            painter.setFont(font)
            painter.drawText(image.rect(), Qt.AlignCenter, text)
            painter.end()
        
        return image
    
    @staticmethod
    def create_placeholder_qpixmap(width: int, height: int, text: str = "") -> QPixmap:
        """
        Create a placeholder QPixmap.
        
        Parameters
        ----------
        width : int
            Pixmap width
        height : int
            Pixmap height
        text : str, optional
            Text to display
            
        Returns
        -------
        QPixmap
            Placeholder pixmap
        """
        qimage = ImageConverter.create_placeholder_qimage(width, height, text)
        return QPixmap.fromImage(qimage)


# Convenience functions
def convert_cv_to_qimage(cv_image: np.ndarray) -> Optional[QImage]:
    """Convert OpenCV image to QImage."""
    return ImageConverter.cv_to_qimage(cv_image)


def convert_cv_to_qpixmap(cv_image: np.ndarray) -> Optional[QPixmap]:
    """Convert OpenCV image to QPixmap."""
    return ImageConverter.cv_to_qpixmap(cv_image)
