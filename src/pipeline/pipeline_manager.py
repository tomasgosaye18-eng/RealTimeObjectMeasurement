"""
pipeline/pipeline_manager.py
==============================
Real-time processing pipeline manager (Phase 11).

Coordinates the full frame-processing chain:

    frame in → preprocessing → segmentation → detection
               (contour or YOLO) → optional measurement → result out

Design
------
- Qt-free: plain ``threading`` + ``queue.Queue``.  The GUI layer wraps
  this manager in a thin QObject bridge; results cross threads via
  callbacks registered on the manager.
- Bounded input queue: when processing falls behind, outdated frames
  are dropped according to the configured policy (``drop_oldest`` or
  ``block``), so live display always shows recent data.
- Every frame carries a sequential ID and acquisition timestamp; result
  records echo both so the GUI can reject stale results.
- Each stage can be enabled/disabled at runtime.
- Graceful shutdown; no resource leaks (context manager support).
- Full processing statistics through the embedded MetricsCollector.

The manager supports both contour-based and YOLO-based detection;
the detection method can be switched per frame.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from src.monitoring.metrics_collector import MetricsCollector
from src.monitoring.monitoring_models import PipelineTimingRecord, StageTimingRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FrameTask:
    """
    A single frame submitted for processing.

    Attributes
    ----------
    frame_id : int
        Sequential frame identifier.
    frame : np.ndarray
        BGR image.
    timestamp : float
        Acquisition time (Unix).
    detection_method : str
        ``"contour"`` or ``"yolo"`` for this frame.
    """

    frame_id: int
    frame: np.ndarray
    timestamp: float
    detection_method: str = "contour"


@dataclass
class PipelineResult:
    """
    Output of one pipeline run over one frame.

    Attributes
    ----------
    frame_id : int
        Matches the input ``FrameTask``.
    timestamp : float
        Acquisition timestamp of the source frame.
    completed_at : float
        When processing finished.
    annotated : np.ndarray or None
        Frame annotated with detection / measurement overlays.
    detection_result : Any
        ``DetectionResult`` (contour) or ``YOLOResult``.
    detection_method : str
    measurement_result : Any or None
        ``MeasurementResult`` when measurement ran.
    timing : PipelineTimingRecord
    error : Optional[str]
        Non-fatal error message when a stage failed.
    """

    frame_id: int
    timestamp: float
    completed_at: float
    annotated: Optional[np.ndarray]
    detection_result: Any
    detection_method: str
    measurement_result: Any = None
    binary_mask: Optional[np.ndarray] = None
    timing: PipelineTimingRecord = field(default_factory=PipelineTimingRecord)
    error: Optional[str] = None

    @property
    def age_seconds(self) -> float:
        """Seconds between acquisition and completion (staleness)."""
        return self.completed_at - self.timestamp

    @property
    def is_stale(self) -> bool:
        """True when the result is older than ``STALE_THRESHOLD_SECONDS``."""
        return self.age_seconds > PipelineManager.STALE_THRESHOLD_SECONDS


class PipelineManager:
    """
    Real-time pipeline coordinator.

    Parameters
    ----------
    queue_size : int
        Maximum number of pending frames (bounded queue).
    drop_policy : str
        ``"drop_oldest"`` (default) discards the oldest queued frame when
        the queue is full; ``"block"`` blocks the submitter.
    max_processing_width / max_processing_height : int
        Frames larger than this are downscaled before processing
        (measurement calibration scale is pixel-based; frames are only
        downscaled for *detection speed* and the original frame is used
        for display.  Set to 0 to disable resizing.)
    """

    STALE_THRESHOLD_SECONDS: float = 2.0
    _SENTINEL = None  # poison pill for the worker

    def __init__(
        self,
        queue_size: int = 3,
        drop_policy: str = "drop_oldest",
        max_processing_width: int = 0,
        max_processing_height: int = 0,
        detection_method: str = "contour",
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        if drop_policy not in ("drop_oldest", "block"):
            raise ValueError("drop_policy must be 'drop_oldest' or 'block'")

        self._queue: "queue.Queue[Optional[FrameTask]]" = queue.Queue(maxsize=queue_size)
        self._drop_policy = drop_policy
        self._max_w = max(int(max_processing_width), 0)
        self._max_h = max(int(max_processing_height), 0)
        self._detection_method = detection_method

        # Engine caches (created lazily in the worker thread)
        self._preprocess_engine = None
        self._segment_engine = None
        self._contour_detector = None
        self._yolo_detector = None
        self._hybrid_pipeline = None

        # Stage toggles
        self._stages_enabled = {
            "preprocessing": True,
            "segmentation": True,
            "detection": True,
            "measurement": False,
        }
        self._stages_lock = threading.Lock()

        # Result callbacks (called in the worker thread)
        self._callbacks: List[Callable[[PipelineResult], None]] = []
        self._callbacks_lock = threading.Lock()

        # Worker
        self._worker: Optional[threading.Thread] = None
        self._running = False

        # Stats
        self._frame_counter = 0
        self._counter_lock = threading.Lock()
        self._metrics = MetricsCollector(max_history=300)
        self._frames_submitted = 0
        self._frames_dropped = 0
        self._frames_processed = 0

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def add_result_callback(self, callback: Callable[[PipelineResult], None]) -> None:
        """Register a result listener (called from the worker thread)."""
        with self._callbacks_lock:
            self._callbacks.append(callback)

    def remove_result_callback(self, callback: Callable[[PipelineResult], None]) -> None:
        with self._callbacks_lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)

    def _emit_result(self, result: PipelineResult) -> None:
        with self._callbacks_lock:
            callbacks = list(self._callbacks)
        for cb in callbacks:
            try:
                cb(result)
            except Exception as e:
                logger.error("Result callback failed: %s", e)

    # ------------------------------------------------------------------
    # Stage configuration
    # ------------------------------------------------------------------

    def set_stage_enabled(self, stage: str, enabled: bool) -> None:
        """Enable or disable a stage: preprocessing|segmentation|detection|measurement."""
        if stage not in self._stages_enabled:
            raise ValueError(f"Unknown stage: {stage}")
        with self._stages_lock:
            self._stages_enabled[stage] = bool(enabled)

    def is_stage_enabled(self, stage: str) -> bool:
        with self._stages_lock:
            return self._stages_enabled.get(stage, True)

    def set_detection_method(self, method: str) -> None:
        """Switch between ``"contour"``, ``"yolo"`` and ``"hybrid"``."""
        if method not in ("contour", "yolo", "hybrid"):
            raise ValueError("method must be 'contour', 'yolo' or 'hybrid'")
        self._detection_method = method

    @property
    def detection_method(self) -> str:
        return self._detection_method

    # ------------------------------------------------------------------
    # Frame submission
    # ------------------------------------------------------------------

    def submit_frame(
        self,
        frame: np.ndarray,
        detection_method: Optional[str] = None,
    ) -> bool:
        """
        Enqueue a frame for processing.

        Returns
        -------
        bool
            True when accepted; False when dropped (queue full under
            ``drop_oldest`` the oldest frame was discarded to make room,
            which still returns True for the new frame — check
            ``stats['frames_dropped']`` to observe discards).
        """
        if not self._running:
            return False
        if frame is None or frame.size == 0:
            return False

        method = detection_method or self._detection_method

        with self._counter_lock:
            self._frame_counter += 1
            frame_id = self._frame_counter

        task = FrameTask(
            frame_id=frame_id,
            frame=frame,
            timestamp=time.time(),
            detection_method=method,
        )
        self._frames_submitted += 1

        if self._drop_policy == "drop_oldest":
            # Make room by discarding the oldest pending frame
            while True:
                try:
                    self._queue.put_nowait(task)
                    return True
                except queue.Full:
                    try:
                        self._queue.get_nowait()  # discard oldest
                        self._frames_dropped += 1
                        logger.debug("Dropped outdated frame (backlog)")
                    except queue.Empty:
                        continue
        else:
            try:
                self._queue.put(task, timeout=0.5)
                return True
            except queue.Full:
                self._frames_dropped += 1
                return False

    def _resize_if_needed(self, frame: np.ndarray) -> np.ndarray:
        """Downscale a frame when it exceeds the configured resolution cap."""
        if self._max_w <= 0 or self._max_h <= 0:
            return frame
        h, w = frame.shape[:2]
        if w <= self._max_w and h <= self._max_h:
            return frame
        try:
            import cv2
            scale = min(self._max_w / w, self._max_h / h)
            return cv2.resize(
                frame, (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        except Exception:
            return frame

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the processing worker thread."""
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(
            target=self._worker_loop, name="pipeline-manager", daemon=True
        )
        self._worker.start()
        logger.info("Pipeline manager started (%s, queue=%d)", self._detection_method, self._queue.maxsize)

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the worker, discard pending frames, and release engines."""
        if not self._running:
            return
        self._running = False
        # Unblock the worker
        try:
            self._queue.put_nowait(self._SENTINEL)
        except queue.Full:
            pass
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)
        self._worker = None
        # Discard any remaining frames
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._release_engines()
        logger.info(
            "Pipeline manager stopped (submitted=%d processed=%d dropped=%d)",
            self._frames_submitted, self._frames_processed, self._frames_dropped,
        )

    def _release_engines(self) -> None:
        """Free engine references; release the YOLO model when loaded."""
        if self._yolo_detector is not None:
            try:
                self._yolo_detector.release()
            except Exception as e:
                logger.warning("YOLO release failed: %s", e)
        if self._hybrid_pipeline is not None:
            try:
                self._hybrid_pipeline.detector.release()
            except Exception as e:
                logger.warning("Hybrid pipeline release failed: %s", e)
        self._preprocess_engine = None
        self._segment_engine = None
        self._contour_detector = None
        self._yolo_detector = None
        self._hybrid_pipeline = None

    def __enter__(self) -> "PipelineManager":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def pending_frames(self) -> int:
        return self._queue.qsize()

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------

    def _ensure_engines(self, method: str) -> None:
        """Lazily create the engines needed for *method* (cached)."""
        if self._preprocess_engine is None:
            from src.preprocessing import PreprocessingEngine
            self._preprocess_engine = PreprocessingEngine()
        if self._segment_engine is None:
            from src.segmentation import SegmentationEngine
            self._segment_engine = SegmentationEngine()
        if method == "yolo":
            if self._yolo_detector is None:
                from src.yolo import YOLODetector
                from config.settings import settings
                from pathlib import Path
                self._yolo_detector = YOLODetector()
                self._yolo_detector.initialize()
        elif method == "hybrid":
            if self._hybrid_pipeline is None:
                from src.pipeline.detection_classification_pipeline import (
                    DetectionClassificationPipeline,
                )
                self._hybrid_pipeline = DetectionClassificationPipeline()
                self._hybrid_pipeline.detector.initialize()
        else:
            if self._contour_detector is None:
                from src.detection import ContourDetector
                self._contour_detector = ContourDetector()

    def _worker_loop(self) -> None:
        """Main processing loop (runs in the worker thread)."""
        while self._running:
            try:
                task = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if task is self._SENTINEL or task is None:
                break

            result = self._process_task(task)
            self._frames_processed += 1
            self._emit_result(result)

    def _process_task(self, task: FrameTask) -> PipelineResult:
        """Run the full chain for one frame."""
        method = task.detection_method
        timing = PipelineTimingRecord(
            frame_id=task.frame_id,
            total_duration_ms=0.0,
            detection_method=method,
        )
        t0 = time.perf_counter()
        error: Optional[str] = None
        det_result = None
        meas_result = None
        annotated = task.frame
        last_mask: Optional[np.ndarray] = None

        def stage_time(name: str, fn, *a, **kw):
            nonlocal det_result
            ts = time.perf_counter()
            ok = True
            err = None
            out = None
            try:
                out = fn(*a, **kw)
            except Exception as e:
                ok = False
                err = str(e)
            finally:
                rec = StageTimingRecord(
                    stage_name=name,
                    duration_ms=(time.perf_counter() - ts) * 1000.0,
                    success=ok,
                    error_message=err,
                )
                timing.stages.append(rec)
            if not ok and err:
                nonlocal_error(err)
            return out

        def nonlocal_error(msg):
            nonlocal error
            if error is None:
                error = msg

        try:
            self._ensure_engines(method)
        except Exception as e:
            return self._fail(task, timing, t0, annotated, f"Engine init failed: {e}")

        frame = task.frame

        try:
            # --- Preprocessing ---
            if self.is_stage_enabled("preprocessing"):
                gray = stage_time(
                    "preprocessing", self._preprocess_engine.process_frame, frame
                )
            else:
                import cv2
                gray = stage_time("preprocessing", cv2.cvtColor, frame, cv2.COLOR_BGR2GRAY)

            if gray is None:
                return self._fail(task, timing, t0, annotated, error or "Preprocessing failed")

            # --- Segmentation ---
            if self.is_stage_enabled("segmentation"):
                seg_result = stage_time("segmentation", self._segment_engine.segment_image, gray)
                mask = seg_result.binary_mask if seg_result is not None else None
            else:
                mask = None

            # If segmentation produced nothing (disabled or failed),
            # fall back to Otsu binarisation of the grayscale frame so
            # contour detection always receives a proper binary mask.
            if mask is None:
                import cv2 as _cv2
                _g = gray if (gray is not None and gray.dtype.itemsize == 1) else (
                    gray.astype("uint8") if gray is not None else
                    _cv2.cvtColor(frame, _cv2.COLOR_BGR2GRAY)
                )
                _, mask = _cv2.threshold(_g, 0, 255, _cv2.THRESH_BINARY + _cv2.THRESH_OTSU)

            last_mask = mask

            # --- Detection ---
            if self.is_stage_enabled("detection"):
                if method == "yolo" and self._yolo_detector is not None:
                    det_result = stage_time("yolo_inference", self._yolo_detector.detect, frame)
                    count = det_result.detection_count if det_result else 0
                elif method == "hybrid" and self._hybrid_pipeline is not None:
                    outcome = stage_time(
                        "hybrid_inference", self._hybrid_pipeline.process, frame
                    )
                    det_result = outcome.detection_result if outcome else None
                    annotated = outcome.annotated if (outcome and outcome.annotated is not None) else frame
                    count = det_result.detection_count if det_result else 0
                else:
                    det_result = stage_time("contour_detection", self._contour_detector.detect, mask)
                    count = det_result.object_count if det_result else 0
                timing.object_count = count

                # Annotate (hybrid already annotated; skip for it)
                if det_result is not None and method != "hybrid":
                    try:
                        if method == "yolo":
                            from src.yolo import YOLOVisualizer
                            annotated = YOLOVisualizer().draw(frame.copy(), det_result)
                        else:
                            from src.detection import DetectionVisualizer
                            annotated = DetectionVisualizer().draw(frame.copy(), det_result)
                    except Exception as e:
                        logger.debug("Annotation failed: %s", e)
                        annotated = frame

            # --- Measurement (optional) ---
            if (
                self.is_stage_enabled("measurement")
                and det_result is not None
            ):
                try:
                    from src.gui.app_controller import AppController  # avoid circular
                except Exception:
                    pass
                meas_result = None  # measurement is driven by the GUI bridge

        except Exception as e:
            error = str(e)
            logger.exception("Pipeline task %d failed", task.frame_id)

        timing.total_duration_ms = (time.perf_counter() - t0) * 1000.0
        self._metrics.record_pipeline(timing)

        return PipelineResult(
            frame_id=task.frame_id,
            timestamp=task.timestamp,
            completed_at=time.time(),
            annotated=annotated,
            detection_result=det_result,
            detection_method=method,
            measurement_result=meas_result,
            binary_mask=last_mask,
            timing=timing,
            error=error,
        )

    def _fail(
        self, task: FrameTask, timing: PipelineTimingRecord, t0: float,
        annotated: np.ndarray, message: str,
    ) -> PipelineResult:
        timing.total_duration_ms = (time.perf_counter() - t0) * 1000.0
        self._metrics.record_pipeline(timing)
        logger.error("Frame %d failed: %s", task.frame_id, message)
        return PipelineResult(
            frame_id=task.frame_id,
            timestamp=task.timestamp,
            completed_at=time.time(),
            annotated=annotated,
            detection_result=None,
            detection_method=task.detection_method,
            timing=timing,
            error=message,
        )

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Processing statistics for GUI display."""
        return {
            "frames_submitted": self._frames_submitted,
            "frames_processed": self._frames_processed,
            "frames_dropped": self._frames_dropped,
            "pending_frames": self.pending_frames,
            "detection_method": self._detection_method,
            "pipeline": self._metrics.pipeline_stats(),
        }

    @property
    def metrics(self) -> MetricsCollector:
        return self._metrics
