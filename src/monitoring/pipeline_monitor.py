"""
monitoring/pipeline_monitor.py
================================
Pipeline-level monitoring wrapper (Phase 11).

Wraps calls into the CV processing stages and decorates the results
with timing data.  Returns a ``PipelineTimingRecord`` alongside the
normal stage output so the GUI can display processing durations without
needing to instrument the core CV modules.

This module only imports CV modules inside functions (lazy) so it
remains importable even when OpenCV is unavailable.

Usage
-----
    from src.monitoring.pipeline_monitor import PipelineMonitor
    from src.monitoring.performance_monitor import PerformanceMonitor

    pm = PipelineMonitor(PerformanceMonitor(enabled=True))

    timed, gray = pm.run_preprocessing(image)
    timed, seg_result = pm.run_segmentation(gray)
    timed, det_result = pm.run_contour_detection(seg_result.binary_mask)
    timed, meas_result = pm.run_measurement(det_result, calibration_profile)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional, Tuple

import numpy as np

from src.monitoring.monitoring_models import PipelineTimingRecord, StageTimingRecord

logger = logging.getLogger(__name__)


class PipelineMonitor:
    """
    Instruments each processing stage with timing metadata.

    Parameters
    ----------
    performance_monitor : PerformanceMonitor, optional
        Shared performance monitor.  When None a minimal stub is used so
        callers never need to guard against None.
    """

    def __init__(self, performance_monitor=None) -> None:
        self._pm = performance_monitor
        self._frame_counter = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _time_stage(self, name: str, fn, *args, **kwargs) -> Tuple[StageTimingRecord, Any]:
        """
        Run *fn* with *args*/*kwargs*, wrap the result in a StageTimingRecord.

        Returns
        -------
        (StageTimingRecord, result)
            ``result`` is the return value of ``fn``; on exception
            ``result`` is None and ``record.success`` is False.
        """
        t0 = time.perf_counter()
        success = True
        error_msg = None
        result = None
        try:
            result = fn(*args, **kwargs)
        except Exception as e:
            success = False
            error_msg = str(e)
            logger.error("Stage '%s' failed: %s", name, e)
        finally:
            duration_ms = (time.perf_counter() - t0) * 1000.0

        record = StageTimingRecord(
            stage_name=name,
            duration_ms=duration_ms,
            success=success,
            error_message=error_msg,
            timestamp=time.time(),
        )
        return record, result

    # ------------------------------------------------------------------
    # Individual stage monitors
    # ------------------------------------------------------------------

    def run_preprocessing(
        self,
        image: np.ndarray,
        engine=None,
        config=None,
    ) -> Tuple[StageTimingRecord, Optional[np.ndarray]]:
        """
        Time the preprocessing stage.

        Parameters
        ----------
        image : np.ndarray
            BGR input image.
        engine : PreprocessingEngine, optional
            If provided, its ``process_frame`` method is called.  When
            None, a default ``PreprocessingEngine`` is instantiated.
        config : PreprocessingConfig, optional
            Passed to a fresh engine when *engine* is None.
        """
        if engine is None:
            from src.preprocessing import PreprocessingEngine, PreprocessingConfig
            engine = PreprocessingEngine(config or PreprocessingConfig())

        record, result = self._time_stage(
            "preprocessing", engine.process_frame, image
        )
        if self._pm is not None:
            self._pm.frame_processed()
        return record, result

    def run_segmentation(
        self,
        gray: np.ndarray,
        engine=None,
        config=None,
    ) -> Tuple[StageTimingRecord, Any]:
        """Time the segmentation stage."""
        if engine is None:
            from src.segmentation import SegmentationEngine, SegmentationConfig
            engine = SegmentationEngine(config or SegmentationConfig())

        return self._time_stage("segmentation", engine.segment_image, gray)

    def run_contour_detection(
        self,
        binary_mask: np.ndarray,
        detector=None,
        config=None,
    ) -> Tuple[StageTimingRecord, Any]:
        """Time contour detection."""
        if detector is None:
            from src.detection import ContourDetector, DetectionConfig
            detector = ContourDetector(config or DetectionConfig())

        return self._time_stage("contour_detection", detector.detect, binary_mask)

    def run_yolo_detection(
        self,
        image: np.ndarray,
        detector,
    ) -> Tuple[StageTimingRecord, Any]:
        """Time YOLO inference.  *detector* must be initialized."""
        return self._time_stage("yolo_inference", detector.detect, image)

    def run_measurement(
        self,
        detection_result: Any,
        calibration_profile: Any,
        engine=None,
        config=None,
    ) -> Tuple[StageTimingRecord, Any]:
        """Time the measurement stage (contour or YOLO adapter)."""
        is_yolo = hasattr(detection_result, "detections")

        if is_yolo:
            from src.measurement import YOLOMeasurementAdapter
            adapter = YOLOMeasurementAdapter()
            return self._time_stage(
                "measurement_yolo", adapter.measure, detection_result, calibration_profile
            )
        else:
            from src.measurement import MeasurementEngine, MeasurementConfig
            eng = engine or MeasurementEngine(config or MeasurementConfig())
            return self._time_stage(
                "measurement_contour", eng.measure, detection_result, calibration_profile
            )

    # ------------------------------------------------------------------
    # Full pipeline run
    # ------------------------------------------------------------------

    def run_full_pipeline(
        self,
        image: np.ndarray,
        calibration_profile=None,
        preprocess_engine=None,
        segment_engine=None,
        contour_detector=None,
        yolo_detector=None,
        detection_method: str = "contour",
        measure: bool = False,
    ) -> Tuple[PipelineTimingRecord, dict]:
        """
        Run the complete image processing pipeline and collect timings.

        Parameters
        ----------
        image : np.ndarray
            BGR input image.
        calibration_profile : CalibrationProfile, optional
            Required for physical measurements.
        preprocess_engine, segment_engine, contour_detector, yolo_detector : optional
            Pre-initialized engine instances.  Freshly created when None.
        detection_method : str
            ``"contour"`` or ``"yolo"``.
        measure : bool
            Run measurement after detection.

        Returns
        -------
        (PipelineTimingRecord, results)
            ``results`` contains the intermediate outputs keyed by stage
            name: ``preprocessed``, ``seg_result``, ``detection_result``,
            ``measurement_result``.
        """
        self._frame_counter += 1
        pipeline_record = PipelineTimingRecord(
            frame_id=self._frame_counter,
            total_duration_ms=0.0,
            detection_method=detection_method,
        )
        results: dict = {}
        t_pipeline_start = time.perf_counter()

        # --- Preprocessing ---
        stage_rec, gray = self.run_preprocessing(image, engine=preprocess_engine)
        pipeline_record.stages.append(stage_rec)
        if not stage_rec.success or gray is None:
            pipeline_record.total_duration_ms = (time.perf_counter() - t_pipeline_start) * 1000
            return pipeline_record, results
        results["preprocessed"] = gray

        # --- Segmentation ---
        stage_rec, seg_result = self.run_segmentation(gray, engine=segment_engine)
        pipeline_record.stages.append(stage_rec)
        if not stage_rec.success or seg_result is None:
            pipeline_record.total_duration_ms = (time.perf_counter() - t_pipeline_start) * 1000
            return pipeline_record, results
        results["seg_result"] = seg_result

        # --- Detection ---
        if detection_method == "yolo" and yolo_detector is not None:
            stage_rec, det_result = self.run_yolo_detection(image, yolo_detector)
        else:
            stage_rec, det_result = self.run_contour_detection(
                seg_result.binary_mask, detector=contour_detector
            )
        pipeline_record.stages.append(stage_rec)
        if det_result is not None:
            results["detection_result"] = det_result
            pipeline_record.object_count = (
                det_result.detection_count
                if hasattr(det_result, "detection_count")
                else getattr(det_result, "object_count", 0)
            )

        # --- Measurement (optional) ---
        if measure and calibration_profile is not None and det_result is not None:
            stage_rec, meas_result = self.run_measurement(det_result, calibration_profile)
            pipeline_record.stages.append(stage_rec)
            if meas_result is not None:
                results["measurement_result"] = meas_result

        pipeline_record.total_duration_ms = (time.perf_counter() - t_pipeline_start) * 1000.0

        # Push to the shared collector
        if self._pm is not None and self._pm.enabled:
            self._pm.collector.record_pipeline(pipeline_record)

        return pipeline_record, results
