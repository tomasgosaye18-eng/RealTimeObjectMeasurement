"""
detection_worker.py
===================
Background worker for object detection (contour or YOLO).

For contour detection the full Phase 3 → 4 → 5 pipeline is used via
DetectionPipeline.process_frame(), which preprocesses the BGR image and
produces a binary mask before running the contour detector.  Passing a
raw BGR image directly to ContourDetector would raise an error because
it expects a 2-D grayscale binary mask.
"""

import numpy as np
from PySide6.QtCore import QObject, Signal
from typing import Optional

from src.detection import DetectionConfig, DetectionResult
from src.detection.detection_pipeline import DetectionPipeline
from src.yolo import YOLODetector, YOLOConfig, YOLOResult


class DetectionWorker(QObject):
    """Background worker for object detection."""
    
    detection_complete = Signal(object)  # DetectionResult, YOLOResult, or DetectionClassificationOutcome
    error_occurred = Signal(str)
    finished = Signal()
    
    def __init__(
        self,
        image: np.ndarray,
        method: str = "contour",  # "contour", "yolo", or "hybrid"
        detection_config: Optional[DetectionConfig] = None,
        yolo_config: Optional[YOLOConfig] = None,
        yolo_detector: Optional[YOLODetector] = None,
        contour_pipeline: Optional[DetectionPipeline] = None,
        hybrid_pipeline=None,
    ):
        super().__init__()
        self._image = image
        self._method = method
        self._detection_config = detection_config
        self._yolo_config = yolo_config
        self._yolo_detector = yolo_detector
        self._contour_pipeline = contour_pipeline
        self._hybrid_pipeline = hybrid_pipeline
    
    def run(self) -> None:
        """Run detection."""
        try:
            if self._method == "contour":
                pipeline = self._contour_pipeline or DetectionPipeline(
                    self._detection_config
                )
                det_result, seg_result = pipeline.process_frame(self._image)
                self.detection_complete.emit(det_result)
            
            elif self._method == "yolo":
                if self._yolo_detector is None:
                    self._yolo_detector = YOLODetector(self._yolo_config)
                    self._yolo_detector.initialize()
                result = self._yolo_detector.detect(self._image)
                self.detection_complete.emit(result)

            elif self._method == "hybrid":
                if self._hybrid_pipeline is None:
                    from src.pipeline.detection_classification_pipeline import (
                        DetectionClassificationPipeline,
                    )
                    self._hybrid_pipeline = DetectionClassificationPipeline()
                    self._hybrid_pipeline.detector.initialize()
                outcome = self._hybrid_pipeline.process(self._image)
                self.detection_complete.emit(outcome)
        
        except Exception as e:
            self.error_occurred.emit(f"Detection error: {e}")
        
        finally:
            self.finished.emit()
