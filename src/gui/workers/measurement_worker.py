"""
measurement_worker.py
=====================
Background worker for object measurement.
"""

from PySide6.QtCore import QObject, Signal
from typing import Optional

from src.measurement import MeasurementEngine, MeasurementConfig, MeasurementResult
from src.detection import DetectionResult
from src.calibration import CalibrationProfile
from src.yolo import YOLOMeasurementAdapter, YOLOResult


class MeasurementWorker(QObject):
    """Background worker for Phase 7 measurement processing."""
    
    measurement_complete = Signal(object)  # MeasurementResult
    error_occurred = Signal(str)
    finished = Signal()
    
    def __init__(
        self,
        detection_result,
        calibration_profile: CalibrationProfile,
        config: Optional[MeasurementConfig] = None,
        is_yolo: bool = False
    ):
        super().__init__()
        self._detection_result = detection_result
        self._calibration_profile = calibration_profile
        self._config = config
        self._is_yolo = is_yolo
    
    def run(self) -> None:
        """Run measurement."""
        try:
            if self._is_yolo:
                adapter = YOLOMeasurementAdapter()
                result = adapter.measure(self._detection_result, self._calibration_profile)
            else:
                engine = MeasurementEngine(self._config)
                result = engine.measure(self._detection_result, self._calibration_profile)
            
            self.measurement_complete.emit(result)
        
        except Exception as e:
            self.error_occurred.emit(f"Measurement error: {e}")
        
        finally:
            self.finished.emit()
