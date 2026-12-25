"""
image_processing_worker.py
===========================
Background worker for image preprocessing and segmentation.
"""

import numpy as np
from PySide6.QtCore import QObject, Signal
from typing import Optional

from src.preprocessing import PreprocessingEngine, PreprocessingConfig
from src.segmentation import SegmentationEngine, SegmentationConfig


class ImageProcessingWorker(QObject):
    """Background worker for Phase 3-4 processing."""
    
    processing_complete = Signal(np.ndarray, dict)  # result_image, metadata
    error_occurred = Signal(str)
    finished = Signal()
    
    def __init__(
        self,
        image: np.ndarray,
        preprocess_config: Optional[PreprocessingConfig] = None,
        segment_config: Optional[SegmentationConfig] = None,
        apply_preprocessing: bool = True,
        apply_segmentation: bool = True
    ):
        super().__init__()
        self._image = image
        self._preprocess_config = preprocess_config
        self._segment_config = segment_config
        self._apply_preprocessing = apply_preprocessing
        self._apply_segmentation = apply_segmentation
    
    def run(self) -> None:
        """Process image."""
        try:
            result = self._image.copy()
            metadata = {}
            
            # Preprocessing
            if self._apply_preprocessing:
                engine = PreprocessingEngine(self._preprocess_config)
                result = engine.process_frame(result)
                metadata['preprocessing'] = 'applied'
            
            # Segmentation
            if self._apply_segmentation:
                engine = SegmentationEngine(self._segment_config)
                seg_result = engine.segment_image(result)
                result = seg_result.binary_mask
                metadata['segmentation'] = seg_result.mask_statistics
            
            self.processing_complete.emit(result, metadata)
        
        except Exception as e:
            self.error_occurred.emit(f"Processing error: {e}")
        
        finally:
            self.finished.emit()
