"""
monitoring/performance_monitor.py
===================================
Central performance monitor (Phase 11).

Combines:
- Stage timing (context manager + explicit record API)
- FPS tracking (rolling window + lifetime average)
- System resource sampling (SystemMonitor, background thread)
- Metrics storage (MetricsCollector)

Qt-free.  The background sampler is a plain ``threading.Thread`` with
a daemon flag so it never blocks interpreter exit.  GUI code polls
``get_snapshot()`` on its own timer.

Usage
-----
    monitor = PerformanceMonitor(interval_seconds=1.0, enabled=True)
    monitor.start()

    with monitor.stage("preprocessing"):
        ...                         # timed automatically

    with monitor.pipeline_run(detection_method="contour") as run:
        with monitor.stage("segmentation"):
            ...
        with monitor.stage("detection"):
            ...

    monitor.stop()
    print(monitor.get_snapshot().as_dict())
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

from src.monitoring.metrics_collector import MetricsCollector
from src.monitoring.monitoring_models import (
    FPSRecord,
    PipelineTimingRecord,
    PerformanceSnapshot,
    StageTimingRecord,
)
from src.monitoring.system_monitor import SystemMonitor

logger = logging.getLogger(__name__)


class _PipelineRunHandle:
    """Internal handle returned by ``PerformanceMonitor.pipeline_run``."""

    def __init__(self, monitor: "PerformanceMonitor", record: PipelineTimingRecord):
        self._monitor = monitor
        self.record = record
        self._t_start = time.perf_counter()

    def finish(self) -> PipelineTimingRecord:
        """Finalize the run and store it in the collector."""
        self.record.total_duration_ms = (time.perf_counter() - self._t_start) * 1000.0
        self._monitor._collector.record_pipeline(self.record)
        return self.record


class PerformanceMonitor:
    """
    Monitors stage durations, FPS, and system resources.

    Parameters
    ----------
    interval_seconds : float
        System resource sampling interval for the background thread.
    enabled : bool
        Master switch.  When False, ``stage()`` and ``pipeline_run()``
        become no-ops (near-zero overhead) and no background sampling
        occurs.
    max_history : int
        Size of the rolling metrics history.
    """

    def __init__(
        self,
        interval_seconds: float = 1.0,
        enabled: bool = True,
        max_history: int = 300,
    ) -> None:
        self._interval = max(0.1, float(interval_seconds))
        self._enabled = bool(enabled)
        self._collector = MetricsCollector(max_history=max_history)
        self._system_monitor = SystemMonitor()

        # FPS tracking
        self._fps_lock = threading.Lock()
        self._frame_times: list = []
        self._fps_window = 2.0  # seconds for instantaneous FPS
        self._fps_frames_total = 0
        self._fps_started_at: Optional[float] = None
        self._last_fps: float = 0.0
        self._avg_fps: float = 0.0

        # Background sampler
        self._sampler_thread: Optional[threading.Thread] = None
        self._running = False

        # Pipeline frame counter
        self._frame_id_counter = 0
        self._frame_id_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background resource-sampling thread."""
        if not self._enabled:
            logger.debug("Performance monitoring disabled — sampler not started")
            return
        if self._running:
            return
        self._running = True
        self._sampler_thread = threading.Thread(
            target=self._sampler_loop, name="perf-monitor-sampler", daemon=True
        )
        self._sampler_thread.start()
        logger.debug("Performance monitor started (interval=%.2fs)", self._interval)

    def stop(self) -> None:
        """Stop the background sampler and release the thread."""
        self._running = False
        if self._sampler_thread is not None and self._sampler_thread.is_alive():
            self._sampler_thread.join(timeout=2.0)
        self._sampler_thread = None
        logger.debug("Performance monitor stopped")

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        """Toggle monitoring at runtime (start/stop sampler as needed)."""
        changed = enabled != self._enabled
        self._enabled = enabled
        if not changed:
            return
        if enabled:
            self.start()
        else:
            self.stop()

    def _sampler_loop(self) -> None:
        """Background loop capturing resource snapshots."""
        while self._running:
            try:
                snapshot = self._system_monitor.get_snapshot()
                self._collector.record_resources(snapshot)
            except Exception as e:  # pragma: no cover - defensive
                logger.debug("Resource sampling failed: %s", e)
            time.sleep(self._interval)

    # ------------------------------------------------------------------
    # Stage / pipeline timing
    # ------------------------------------------------------------------

    def next_frame_id(self) -> int:
        """Return the next sequential frame identifier."""
        with self._frame_id_lock:
            self._frame_id_counter += 1
            return self._frame_id_counter

    @contextmanager
    def stage(self, name: str) -> Iterator[StageTimingRecord]:
        """
        Time a named processing stage.

        Yields a ``StageTimingRecord`` that the caller can annotate
        (e.g. set ``object_count``); ``duration_ms`` is filled on exit.
        """
        record = StageTimingRecord(stage_name=name, duration_ms=0.0, timestamp=time.time())
        if not self._enabled:
            # No-op with minimal overhead
            try:
                yield record
            except Exception as e:
                record.success = False
                record.error_message = str(e)
                raise
            return

        t0 = time.perf_counter()
        try:
            yield record
        except Exception as e:
            record.duration_ms = (time.perf_counter() - t0) * 1000.0
            record.success = False
            record.error_message = str(e)
            raise
        else:
            record.duration_ms = (time.perf_counter() - t0) * 1000.0

    @contextmanager
    def pipeline_run(
        self,
        detection_method: str = "contour",
        frame_id: Optional[int] = None,
    ) -> Iterator[_PipelineRunHandle]:
        """
        Time a complete pipeline run covering several stages.

        Yields a handle; attach ``record.stages`` entries by using the
        nested ``stage()`` context manager, then set ``object_count``
        before the block exits.
        """
        fid = frame_id if frame_id is not None else self.next_frame_id()
        record = PipelineTimingRecord(
            frame_id=fid, total_duration_ms=0.0,
            detection_method=detection_method,
        )
        handle = _PipelineRunHandle(self, record)

        # Temporarily redirect stage records into this run
        original_stage = self.stage

        def capturing_stage(name: str):
            gen = original_stage(name)
            stage_record = gen.__enter__()

            class _StageRecorder:
                def __enter__(self_):
                    return stage_record

                def __exit__(self_, exc_type, exc, tb):
                    gen.__exit__(exc_type, exc, tb)
                    handle.record.stages.append(stage_record)
                    return False

            return _StageRecorder()

        self.stage = capturing_stage  # type: ignore[method-assign]
        try:
            yield handle
        finally:
            self.stage = original_stage  # type: ignore[method-assign]
            if self._enabled:
                handle.finish()

    # ------------------------------------------------------------------
    # FPS
    # ------------------------------------------------------------------

    def frame_processed(self) -> None:
        """Record that one frame was processed (for FPS computation)."""
        now = time.time()
        with self._fps_lock:
            if self._fps_started_at is None:
                self._fps_started_at = now
            self._frame_times.append(now)
            self._fps_frames_total += 1

            # Drop timestamps older than the rolling window
            cutoff = now - self._fps_window
            while self._frame_times and self._frame_times[0] < cutoff:
                self._frame_times.pop(0)

            window_count = len(self._frame_times)
            if window_count >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                if span > 0:
                    self._last_fps = (window_count - 1) / span

            elapsed_total = now - self._fps_started_at
            if elapsed_total > 0 and self._fps_frames_total > 0:
                self._avg_fps = self._fps_frames_total / elapsed_total

    def get_fps_record(self) -> FPSRecord:
        """Return the current instantaneous and average FPS."""
        with self._fps_lock:
            return FPSRecord(
                current_fps=self._last_fps,
                average_fps=self._avg_fps,
                window_seconds=self._fps_window,
            )

    def reset_fps(self) -> None:
        """Reset FPS counters (e.g. when a new camera session starts)."""
        with self._fps_lock:
            self._frame_times.clear()
            self._fps_frames_total = 0
            self._fps_started_at = None
            self._last_fps = 0.0
            self._avg_fps = 0.0

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def get_snapshot(self) -> PerformanceSnapshot:
        """
        Build a snapshot from the latest data without blocking.

        When no resource sample exists yet (sampler just started), a
        fresh single-shot snapshot is taken inline.
        """
        resources = self._collector.latest_resources()
        if resources is None:
            resources = self._system_monitor.get_snapshot()
            self._collector.record_resources(resources)

        fps = self.get_fps_record()
        if fps.current_fps > 0 or fps.average_fps > 0:
            self._collector.record_fps(fps)

        return PerformanceSnapshot(
            fps=fps,
            resources=resources,
            last_pipeline=self._collector.latest_pipeline(),
            monitoring_enabled=self._enabled,
        )

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def collector(self) -> MetricsCollector:
        """Access the underlying metrics collector."""
        return self._collector

    @property
    def system_monitor(self) -> SystemMonitor:
        """Access the underlying system monitor."""
        return self._system_monitor

    def get_stats(self) -> Dict:
        """Convenience: full metrics summary."""
        return self._collector.get_summary()

    def __enter__(self) -> "PerformanceMonitor":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
