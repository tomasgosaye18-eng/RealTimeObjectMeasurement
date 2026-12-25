"""
app_controller.py
=================
Application controller that coordinates GUI with CV engines.

Responsibilities:
- Manage application state (camera, detection, calibration)
- Coordinate image loading and processing
- Route results to appropriate GUI pages
- Provide a clean interface hiding engine complexity
"""

import logging
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

from PySide6.QtCore import QObject, Signal, QThread

from config.settings import settings
from src.calibration import CalibrationEngine, CalibrationProfile, CalibrationError
from src.measurement import MeasurementEngine, MeasurementConfig
from src.detection import ContourDetector, DetectionConfig, DetectionResult
from src.preprocessing import PreprocessingEngine, PreprocessingConfig
from src.segmentation import SegmentationEngine, SegmentationConfig
from src.yolo import (
    YOLODetector, YOLOConfig, YOLOResult, YOLOMeasurementAdapter,
    DetectionComparator
)
from src.yolo.exceptions import YOLOError

logger = logging.getLogger(__name__)


class AppState:
    """Current application state."""
    
    def __init__(self):
        # Camera state
        self.camera_connected: bool = False
        self.camera_index: int = 0
        
        # Detection
        self.detection_method: str = "contour"  # "contour" | "yolo"
        self.total_objects_detected: int = 0
        self.total_objects_measured: int = 0
        
        # Calibration
        self.calibration_active: bool = False
        self.active_profile: Optional[CalibrationProfile] = None
        
        # Processing
        self.fps: float = 0.0
        self.processing_busy: bool = False
        self.last_detection_result = None
        self.last_measurement_result = None
        self.last_yolo_result = None
        
        # Images
        self.current_image: Optional[np.ndarray] = None
        self.current_frame: Optional[np.ndarray] = None
        self.current_image_path: str = ""


class AppController(QObject):
    """
    Central application controller.
    
    Signals
    -------
    camera_status_changed : bool
        Camera connected state changed
    calibration_changed : CalibrationProfile | None
        Active calibration profile changed
    detection_complete : object
        New detection results available
    measurement_complete : object
        New measurement results available
    error_occurred : str
        Error message to display
    state_updated : dict
        Application state summary changed
    """
    
    camera_status_changed = Signal(bool)
    calibration_changed = Signal(object)
    detection_complete = Signal(object)
    measurement_complete = Signal(object)
    error_occurred = Signal(str)
    state_updated = Signal(dict)
    
    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        
        self.state = AppState()
        
        # CV Engines (lazy initialized)
        self._calibration_engine: Optional[CalibrationEngine] = None
        self._measurement_engine: Optional[MeasurementEngine] = None
        self._preprocess_engine: Optional[PreprocessingEngine] = None
        self._segment_engine: Optional[SegmentationEngine] = None
        self._contour_detector: Optional[ContourDetector] = None
        self._yolo_detector: Optional[YOLODetector] = None
        self._comparator: Optional[DetectionComparator] = None
        
        # Shared database manager (lazy initialized; shared across pages)
        self._db_manager = None
        
        # Measurement engine / adapter caches
        self._yolo_adapter = None
        
        # Thread management
        self._camera_thread: Optional[QThread] = None
        self._camera_worker = None
        self._processing_threads: List[QThread] = []
        self._yolo_config_last: Optional[YOLOConfig] = None
        
        # Initialize critical engines immediately
        self._init_calibration_engine()
        
        # Phase 11 — performance monitoring
        self._performance_monitor = None
        self._perf_timer = None
        
        # Phase 11 — cached health report
        self._health_report = None
    
    # ------------------------------------------------------------------ #
    # Performance monitoring (Phase 11)                                  #
    # ------------------------------------------------------------------ #
    
    def get_performance_monitor(self):
        """Get (and lazily start) the shared performance monitor."""
        if self._performance_monitor is None:
            from src.monitoring import PerformanceMonitor
            self._performance_monitor = PerformanceMonitor(
                interval_seconds=settings.MONITORING_INTERVAL_MS / 1000.0,
                enabled=settings.MONITORING_ENABLED,
                max_history=settings.METRICS_HISTORY_SIZE,
            )
            self._performance_monitor.start()
        return self._performance_monitor
    
    def get_performance_snapshot(self) -> dict:
        """
        Poll the shared performance monitor (cheap; never blocks).
        
        Returns a plain dict safe to pass across threads.
        """
        monitor = self.get_performance_monitor()
        if not monitor.enabled:
            return {"monitoring_enabled": False}
        return monitor.get_snapshot().as_dict()
    
    def set_monitoring_enabled(self, enabled: bool) -> None:
        """Toggle detailed performance monitoring at runtime."""
        monitor = self.get_performance_monitor()
        monitor.set_enabled(enabled)
        # Persist the choice
        try:
            from dotenv import set_key
            env_path = settings.PROJECT_ROOT / ".env"
            set_key(str(env_path), "MONITORING_ENABLED", "1" if enabled else "0")
        except Exception as e:
            logger.warning("Could not persist monitoring toggle: %s", e)
    
    def get_monitoring_stats(self) -> dict:
        """Full monitoring statistics summary."""
        monitor = self.get_performance_monitor()
        return monitor.get_stats()
    
    def run_health_check(self, database_manager=None, check_camera: bool = False):
        """
        Run the full system health check.
        
        Parameters
        ----------
        database_manager : optional
            Shared DatabaseManager to test connectivity.
        check_camera : bool
            Probe physical camera hardware (slow; off by default).
        
        Returns
        -------
        SystemHealthReport
        """
        from src.monitoring import HealthChecker
        db = database_manager or self._db_manager
        checker = HealthChecker(database_manager=db, check_camera=check_camera)
        self._health_report = checker.run_full_check()
        return self._health_report
    
    def get_last_health_report(self):
        """Return the cached health report, or None if not yet run."""
        return self._health_report
    
    # ------------------------------------------------------------------ #
    # Initialization                                                       #
    # ------------------------------------------------------------------ #
    
    def _init_calibration_engine(self) -> None:
        """Initialize calibration engine and check for active profiles."""
        try:
            self._calibration_engine = CalibrationEngine()
            
            # Try to restore last active profile
            profiles = self._calibration_engine.manager.list_profiles_with_summary()
            if profiles:
                # Load the most recent profile
                profile_ids = sorted(profiles.keys(), reverse=True)
                try:
                    profile = self._calibration_engine.manager.load(profile_ids[0])
                    self._calibration_engine.manager.activate(profile)
                    self.state.calibration_active = True
                    self.state.active_profile = profile
                    logger.info("Restored calibration profile: %s", profile_ids[0])
                except Exception:
                    pass
        
        except Exception as e:
            logger.error("Could not initialize calibration engine: %s", e)
    
    # ------------------------------------------------------------------ #
    # Calibration API                                                      #
    # ------------------------------------------------------------------ #
    
    def get_calibration_engine(self) -> CalibrationEngine:
        """Get the calibration engine, initializing if needed."""
        if self._calibration_engine is None:
            self._calibration_engine = CalibrationEngine()
        return self._calibration_engine
    
    def set_active_calibration(self, profile: CalibrationProfile) -> bool:
        """
        Activate a calibration profile for measurements.
        
        Parameters
        ----------
        profile : CalibrationProfile
            Calibration profile to activate
            
        Returns
        -------
        bool
            True if activated successfully
        """
        try:
            engine = self.get_calibration_engine()
            engine.manager.activate(profile)
            
            self.state.calibration_active = True
            self.state.active_profile = profile
            
            self.calibration_changed.emit(profile)
            self._emit_state()
            
            logger.info("Activated calibration profile: %s", profile.profile_id)
            return True
        
        except Exception as e:
            logger.error("Failed to activate calibration: %s", e)
            self.error_occurred.emit(f"Calibration activation failed: {e}")
            return False
    
    def clear_calibration(self) -> None:
        """Clear the active calibration."""
        self.state.calibration_active = False
        self.state.active_profile = None
        
        if self._calibration_engine:
            try:
                self._calibration_engine.manager.deactivate()
            except Exception:
                pass
        
        self.calibration_changed.emit(None)
        self._emit_state()
    
    def is_calibrated(self) -> bool:
        """Check if a valid calibration is active."""
        return self.state.calibration_active and self.state.active_profile is not None
    
    def get_active_profile(self) -> Optional[CalibrationProfile]:
        """Get the currently active calibration profile."""
        return self.state.active_profile
    
    def get_calibration_profiles(self) -> Dict[str, Any]:
        """Get all available calibration profiles."""
        try:
            engine = self.get_calibration_engine()
            return engine.manager.list_profiles_with_summary()
        except Exception:
            return {}
    
    def get_active_calibration(self):
        """Get the currently active calibration profile (alias for readability)."""
        return self.state.active_profile
    
    # ------------------------------------------------------------------ #
    # Database API                                                        #
    # ------------------------------------------------------------------ #
    
    def get_database_manager(self):
        """
        Get the shared database manager, initializing it on first use.
        
        Returns
        -------
        DatabaseManager or None
            Initialized database manager shared across all pages.
        """
        if self._db_manager is not None:
            return self._db_manager
        try:
            from src.database import DatabaseManager
            self._db_manager = DatabaseManager()
            self._db_manager.initialize()
            logger.info("Shared database manager initialized")
        except Exception as e:
            logger.error("Failed to initialize shared database manager: %s", e)
            self._db_manager = None
        return self._db_manager
    
    # ------------------------------------------------------------------ #
    # Preprocessing API                                                   #
    # ------------------------------------------------------------------ #
    
    def get_preprocessing_engine(
        self,
        config: Optional[PreprocessingConfig] = None
    ) -> PreprocessingEngine:
        """Get preprocessing engine."""
        if config is not None:
            return PreprocessingEngine(config)
        
        if self._preprocess_engine is None:
            self._preprocess_engine = PreprocessingEngine()
        
        return self._preprocess_engine
    
    def preprocess_image(
        self,
        image: np.ndarray,
        config: Optional[PreprocessingConfig] = None
    ) -> Optional[np.ndarray]:
        """
        Apply preprocessing to an image.
        
        Parameters
        ----------
        image : np.ndarray
            Input image
        config : Optional[PreprocessingConfig]
            Processing configuration
            
        Returns
        -------
        Optional[np.ndarray]
            Preprocessed image, or None on error
        """
        try:
            engine = self.get_preprocessing_engine(config)
            return engine.process_frame(image)
        
        except Exception as e:
            logger.error("Preprocessing failed: %s", e)
            self.error_occurred.emit(f"Preprocessing failed: {e}")
            return None
    
    # ------------------------------------------------------------------ #
    # Segmentation API                                                    #
    # ------------------------------------------------------------------ #
    
    def get_segmentation_engine(
        self,
        config: Optional[SegmentationConfig] = None
    ) -> SegmentationEngine:
        """Get segmentation engine."""
        if config is not None:
            return SegmentationEngine(config)
        
        if self._segment_engine is None:
            self._segment_engine = SegmentationEngine()
        
        return self._segment_engine
    
    def segment_image(self, gray_image: np.ndarray, config: Optional[SegmentationConfig] = None):
        """
        Segment a preprocessed image.
        
        Parameters
        ----------
        gray_image : np.ndarray
            Grayscale input image
        config : Optional[SegmentationConfig]
            Segmentation configuration
        """
        try:
            engine = self.get_segmentation_engine(config)
            return engine.segment_image(gray_image)
        
        except Exception as e:
            logger.error("Segmentation failed: %s", e)
            self.error_occurred.emit(f"Segmentation failed: {e}")
            return None
    
    # ------------------------------------------------------------------ #
    # Detection API                                                       #
    # ------------------------------------------------------------------ #
    
    def detect_contours(
        self,
        binary_mask: np.ndarray,
        config: Optional[DetectionConfig] = None
    ) -> Optional[DetectionResult]:
        """
        Run contour detection on a binary mask.
        
        Parameters
        ----------
        binary_mask : np.ndarray
            Binary mask from segmentation
        config : Optional[DetectionConfig]
            Detection configuration
            
        Returns
        -------
        Optional[DetectionResult]
        """
        try:
            if config is not None:
                detector = ContourDetector(config)
            else:
                if self._contour_detector is None:
                    self._contour_detector = ContourDetector()
                detector = self._contour_detector
            
            result = detector.detect(binary_mask)
            self.state.total_objects_detected += result.object_count
            self.state.last_detection_result = result
            self.detection_complete.emit(result)
            self._emit_state()
            
            return result
        
        except Exception as e:
            logger.error("Contour detection failed: %s", e)
            self.error_occurred.emit(f"Detection failed: {e}")
            return None
    
    def detect_yolo(
        self,
        image: np.ndarray,
        config: Optional[YOLOConfig] = None
    ) -> Optional[YOLOResult]:
        """
        Run YOLO detection on an image.
        
        Parameters
        ----------
        image : np.ndarray
            BGR image
        config : Optional[YOLOConfig]
            YOLO configuration
            
        Returns
        -------
        Optional[YOLOResult]
        """
        try:
            # Initialize YOLO only when needed: reuse the cached detector
            # unless a *different* config was explicitly requested.
            needs_init = self._yolo_detector is None
            if config is not None and needs_init is False:
                if self._yolo_config_last != config:
                    needs_init = True
            if needs_init:
                yolo_config = config or self._build_default_yolo_config()
                self._yolo_detector = YOLODetector(yolo_config)
                self._yolo_detector.initialize()
                self._yolo_config_last = yolo_config
            
            result = self._yolo_detector.detect(image)
            self.state.total_objects_detected += result.detection_count
            self.state.last_yolo_result = result
            self.detection_complete.emit(result)
            self._emit_state()
            
            return result
        
        except YOLOError as e:
            logger.error("YOLO detection failed: %s", e)
            self.error_occurred.emit(f"YOLO detection failed: {e}")
            return None
        
        except Exception as e:
            logger.error("YOLO detection error: %s", e)
            self.error_occurred.emit(f"Detection error: {e}")
            return None
    
    def _build_default_yolo_config(self) -> YOLOConfig:
        """Build YOLO config from application settings."""
        from src.yolo import DeviceManager
        
        device = DeviceManager().get_best_device()
        
        return YOLOConfig(
            model_path=Path(settings.YOLO_MODEL_PATH),
            confidence_threshold=float(settings.YOLO_CONFIDENCE_THRESHOLD),
            iou_threshold=float(settings.YOLO_IOU_THRESHOLD),
            device=device,
            allow_download=True,
        )
    
    def run_full_pipeline(
        self,
        image: np.ndarray,
        preprocess_config: Optional[PreprocessingConfig] = None,
        segment_config: Optional[SegmentationConfig] = None,
        detect_config: Optional[DetectionConfig] = None,
        measure: bool = False
    ) -> Dict[str, Any]:
        """
        Run the full Phase 3→4→5→7 pipeline on an image.
        
        Parameters
        ----------
        image : np.ndarray
            BGR input image
        preprocess_config : Optional[PreprocessingConfig]
            Preprocessing configuration
        segment_config : Optional[SegmentationConfig]
            Segmentation configuration
        detect_config : Optional[DetectionConfig]
            Detection configuration
        measure : bool
            Run measurement after detection
            
        Returns
        -------
        Dict[str, Any]
            {preprocessed, segmented, detected, measured, annotated}
        """
        results = {}
        
        try:
            # Record current image in state
            self.state.current_image = image
            
            # Resize the image when it exceeds the configured cap
            frame = image
            max_w = settings.MAX_PROCESSING_WIDTH
            max_h = settings.MAX_PROCESSING_HEIGHT
            if max_w > 0 and max_h > 0:
                h, w = frame.shape[:2]
                if w > max_w or h > max_h:
                    import cv2
                    scale = min(max_w / w, max_h / h)
                    frame = cv2.resize(
                        frame, (int(w * scale), int(h * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
            self.state.current_frame = frame
            
            # Preprocessing
            preprocessed = self.preprocess_image(frame, preprocess_config)
            if preprocessed is None:
                return results
            results['preprocessed'] = preprocessed
            
            # Segmentation
            seg_result = self.segment_image(preprocessed, segment_config)
            if seg_result is None:
                return results
            results['segmented'] = seg_result.binary_mask
            results['seg_result'] = seg_result
            
            # Detection
            det_result = self.detect_contours(seg_result.binary_mask, detect_config)
            if det_result is None:
                return results
            results['detected'] = det_result
            
            # Annotation
            from src.detection import DetectionVisualizer
            annotated = DetectionVisualizer().draw(frame.copy(), det_result)
            results['annotated'] = annotated
            results['frame'] = frame
            
            # Measurement
            if measure and self.is_calibrated():
                meas_result = self.measure_objects(det_result)
                if meas_result:
                    results['measured'] = meas_result
            
            return results
        
        except Exception as e:
            logger.error("Pipeline failed: %s", e)
            self.error_occurred.emit(f"Processing pipeline failed: {e}")
            return results
    
    # ------------------------------------------------------------------ #
    # Measurement API                                                     #
    # ------------------------------------------------------------------ #
    
    def measure_objects(
        self,
        detection_result,
        config: Optional[MeasurementConfig] = None
    ):
        """
        Measure detected objects using active calibration.
        
        Parameters
        ----------
        detection_result : DetectionResult or YOLOResult
            Detection results to measure
        config : Optional[MeasurementConfig]
            Measurement configuration
            
        Returns
        -------
        MeasurementResult or None
        """
        if not self.is_calibrated():
            self.error_occurred.emit(
                "Calibration required for measurement. "
                "Please calibrate the camera first."
            )
            return None
        
        try:
            profile = self.state.active_profile
            
            # Determine if YOLO result
            is_yolo = hasattr(detection_result, 'detections')
            
            if is_yolo:
                adapter = self._yolo_adapter if self._yolo_adapter is not None else YOLOMeasurementAdapter()
                self._yolo_adapter = adapter
                result = adapter.measure(detection_result, profile)
            else:
                if config is not None or self._measurement_engine is None:
                    self._measurement_engine = MeasurementEngine(config)
                result = self._measurement_engine.measure(detection_result, profile)
            
            self.state.total_objects_measured += len(
                result.successful_measurements()
            )
            self.state.last_measurement_result = result
            self.measurement_complete.emit(result)
            self._emit_state()
            
            return result
        
        except Exception as e:
            logger.error("Measurement failed: %s", e)
            self.error_occurred.emit(f"Measurement failed: {e}")
            return None
    
    def request_measurement(self) -> None:
        """
        Request a measurement run using the most recent detection result.
        
        Uses the latest contour or YOLO result stored in state, depending on
        the active detection method, and emits ``measurement_complete`` when
        done (or an error when no detection or calibration is available).
        """
        method = self.state.detection_method
        
        if method == "yolo":
            det = self.state.last_yolo_result
        else:
            det = self.state.last_detection_result
        
        if det is None:
            self.error_occurred.emit(
                "No detection results available. Run a detection first "
                "(Live Detection or Image Processing page)."
            )
            return
        
        if not self.is_calibrated():
            self.error_occurred.emit(
                "Calibration required for measurement. "
                "Please activate a calibration profile first."
            )
            return
        
        self.measure_objects(det)
    
    def set_current_image(self, image: np.ndarray, path: str = "") -> None:
        """Store the current image (and its source path) in application state."""
        self.state.current_image = image
        self.state.current_image_path = path
        self._emit_state()
    
    # ------------------------------------------------------------------ #
    # Comparison API                                                      #
    # ------------------------------------------------------------------ #
    
    def compare_detections(
        self,
        image: np.ndarray,
        yolo_config: Optional[YOLOConfig] = None,
        detect_config: Optional[DetectionConfig] = None,
        preprocess_config: Optional[PreprocessingConfig] = None,
        segment_config: Optional[SegmentationConfig] = None,
    ) -> Dict[str, Any]:
        """
        Run both detection methods and compare results.
        
        Returns
        -------
        Dict[str, Any]
            Comparison results with yolo_result, contour_result,
            comparison_summary, and annotated_image
        """
        import time
        results = {}
        
        try:
            # Contour pipeline
            t0 = time.perf_counter()
            preprocessed = self.preprocess_image(image, preprocess_config)
            if preprocessed is not None:
                seg = self.segment_image(preprocessed, segment_config)
                if seg is not None:
                    contour_result = self.detect_contours(seg.binary_mask, detect_config)
                    results['contour_result'] = contour_result
                    results['contour_time_ms'] = (time.perf_counter() - t0) * 1000
            
            # YOLO pipeline
            t0 = time.perf_counter()
            yolo_result = self.detect_yolo(image, yolo_config)
            results['yolo_result'] = yolo_result
            results['yolo_time_ms'] = (time.perf_counter() - t0) * 1000
            
            # Comparison
            if yolo_result and results.get('contour_result'):
                if self._comparator is None:
                    self._comparator = DetectionComparator()
                
                summary = self._comparator.compare(yolo_result, results['contour_result'])
                results['comparison'] = summary
                
                combined_viz = self._comparator.draw_comparison(
                    image, yolo_result, results['contour_result']
                )
                results['comparison_image'] = combined_viz
        
        except Exception as e:
            logger.error("Comparison failed: %s", e)
            self.error_occurred.emit(f"Detection comparison failed: {e}")
        
        return results
    
    # ------------------------------------------------------------------ #
    # Camera API                                                          #
    # ------------------------------------------------------------------ #
    
    def start_camera(
        self,
        camera_index: int = 0,
        frame_callback=None,
        fps_callback=None,
        error_callback=None
    ) -> bool:
        """
        Start camera acquisition in a background thread.
        
        Parameters
        ----------
        camera_index : int
            Camera device index
        frame_callback : callable
            Callback for new frames (receives np.ndarray)
        fps_callback : callable
            Callback for FPS updates (receives float)
        error_callback : callable
            Callback for errors (receives str)
            
        Returns
        -------
        bool
            True if camera started successfully
        """
        from .workers.camera_worker import CameraWorker
        
        # Stop any existing camera
        self.stop_camera()
        
        try:
            self._camera_thread = QThread()
            self._camera_worker = CameraWorker(camera_index=camera_index)
            self._camera_worker.moveToThread(self._camera_thread)
            
            # Connect signals
            self._camera_thread.started.connect(self._camera_worker.run)
            self._camera_worker.finished.connect(self._camera_thread.quit)
            self._camera_worker.finished.connect(self._camera_worker.deleteLater)
            self._camera_thread.finished.connect(self._camera_thread.deleteLater)
            
            if frame_callback:
                self._camera_worker.frame_ready.connect(frame_callback)
            
            if fps_callback:
                self._camera_worker.fps_updated.connect(fps_callback)
            
            if error_callback:
                self._camera_worker.error_occurred.connect(error_callback)
            
            self._camera_worker.error_occurred.connect(self._on_camera_error)
            
            self._camera_thread.start()
            
            self.state.camera_connected = True
            self.state.camera_index = camera_index
            self.camera_status_changed.emit(True)
            self._emit_state()
            
            logger.info("Camera started on index %d", camera_index)
            return True
        
        except Exception as e:
            logger.error("Failed to start camera: %s", e)
            self.error_occurred.emit(f"Camera start failed: {e}")
            return False
    
    def stop_camera(self) -> None:
        """Stop camera acquisition and release resources."""
        if self._camera_worker is not None:
            self._camera_worker.stop()
        
        if self._camera_thread is not None:
            self._camera_thread.quit()
            timeout_ms = settings.CAMERA_THREAD_STOP_TIMEOUT_MS
            if not self._camera_thread.wait(timeout_ms):
                logger.warning(
                    "Camera thread did not stop within %d ms", timeout_ms
                )
                # Last resort: terminate so the camera handle is freed
                self._camera_thread.terminate()
                self._camera_thread.wait(1000)
        
        self._camera_worker = None
        self._camera_thread = None
        
        self.state.camera_connected = False
        self.camera_status_changed.emit(False)
        self._emit_state()
        
        logger.info("Camera stopped")
    
    def _on_camera_error(self, error_msg: str) -> None:
        """Handle camera errors."""
        self.state.camera_connected = False
        self.camera_status_changed.emit(False)
        self.error_occurred.emit(error_msg)
        self._emit_state()
    
    # ------------------------------------------------------------------ #
    # State                                                               #
    # ------------------------------------------------------------------ #
    
    def _emit_state(self) -> None:
        """Emit current state summary."""
        state_dict = {
            "camera_connected": self.state.camera_connected,
            "camera_index": self.state.camera_index,
            "detection_method": self.state.detection_method,
            "calibration_active": self.state.calibration_active,
            "fps": self.state.fps,
            "total_objects_detected": self.state.total_objects_detected,
            "total_objects_measured": self.state.total_objects_measured,
            "active_profile": (
                self.state.active_profile.name
                if self.state.active_profile else "None"
            ),
            "current_image_path": self.state.current_image_path,
            "last_measurement_result": self.state.last_measurement_result,
            "last_yolo_result": self.state.last_yolo_result,
        }
        self.state_updated.emit(state_dict)
    
    def get_state_summary(self) -> Dict[str, Any]:
        """Get current application state as a dictionary."""
        return {
            "camera_connected": self.state.camera_connected,
            "camera_index": self.state.camera_index,
            "detection_method": self.state.detection_method,
            "calibration_active": self.state.calibration_active,
            "fps": self.state.fps,
            "total_objects_detected": self.state.total_objects_detected,
            "total_objects_measured": self.state.total_objects_measured,
            "active_profile_name": (
                self.state.active_profile.name
                if self.state.active_profile else "None"
            ),
            "current_image_path": self.state.current_image_path,
        }
    
    # ------------------------------------------------------------------ #
    # Cleanup                                                             #
    # ------------------------------------------------------------------ #
    
    def shutdown(self) -> None:
        """Clean shutdown of all resources."""
        logger.info("AppController shutting down...")
        
        # Stop performance monitoring
        if self._performance_monitor is not None:
            try:
                self._performance_monitor.stop()
            except Exception as e:
                logger.warning("Performance monitor stop failed: %s", e)
        
        self.stop_camera()
        
        for thread in list(self._processing_threads):
            if thread.isRunning():
                thread.quit()
                if not thread.wait(2000):
                    logger.warning("Processing thread did not stop in time")
        self._processing_threads.clear()
        
        # Release YOLO model memory
        if self._yolo_detector is not None:
            try:
                self._yolo_detector.release()
            except Exception as e:
                logger.warning("YOLO model release failed: %s", e)
            self._yolo_detector = None
            self._yolo_config_last = None
        
        # Dispose shared database engine
        if self._db_manager is not None:
            try:
                self._db_manager.shutdown()
            except Exception as e:
                logger.warning("Database shutdown failed: %s", e)
            self._db_manager = None
        
        logger.info("AppController shutdown complete")
    
    def run_processing_in_thread(self, worker, callbacks: Dict[str, Any] = None) -> QThread:
        """
        Run a worker in a background thread.
        
        Parameters
        ----------
        worker : QObject
            Worker with a run() method
        callbacks : Dict[str, Any]
            Signal name → callback function mapping
            
        Returns
        -------
        QThread
            The created thread
        """
        thread = QThread()
        worker.moveToThread(thread)
        
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        
        if callbacks:
            for signal_name, callback in callbacks.items():
                sig = getattr(worker, signal_name, None)
                if sig is not None:
                    sig.connect(callback)
        
        # Track thread for cleanup
        self._processing_threads.append(thread)
        thread.finished.connect(lambda: self._processing_threads.remove(thread)
                                 if thread in self._processing_threads else None)
        
        thread.start()
        return thread
