"""
monitoring/metrics_collector.py
================================
Collects and stores a rolling history of monitoring metrics.

The collector is intentionally lightweight and dependency-free — it
only holds plain Python data structures.  Callers push records in and
retrieve summaries out.  Thread safety is provided by a single
``threading.Lock``.

Usage
-----
    collector = MetricsCollector(max_history=300)
    collector.record_pipeline(timing_record)
    collector.record_fps(fps_record)
    collector.record_resources(snapshot)

    summary = collector.get_summary()
"""

from __future__ import annotations

import logging
import statistics
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

from src.monitoring.monitoring_models import (
    FPSRecord,
    PipelineTimingRecord,
    PerformanceSnapshot,
    SystemResourceSnapshot,
)

logger = logging.getLogger(__name__)


class MetricsCollector:
    """
    Rolling store for performance metrics.

    Parameters
    ----------
    max_history : int
        Maximum number of records kept per category.  Older records are
        dropped automatically (deque with maxlen).  Default: 300.
    """

    def __init__(self, max_history: int = 300) -> None:
        if max_history < 1:
            raise ValueError("max_history must be >= 1")
        self._max = max_history
        self._lock = threading.Lock()

        self._pipeline_records: Deque[PipelineTimingRecord] = deque(maxlen=max_history)
        self._fps_records: Deque[FPSRecord] = deque(maxlen=max_history)
        self._resource_snapshots: Deque[SystemResourceSnapshot] = deque(maxlen=max_history)

        self._total_frames: int = 0
        self._total_objects: int = 0
        self._session_start: float = time.time()

    # ------------------------------------------------------------------
    # Push API
    # ------------------------------------------------------------------

    def record_pipeline(self, record: PipelineTimingRecord) -> None:
        """Add a completed pipeline timing record."""
        with self._lock:
            self._pipeline_records.append(record)
            self._total_frames += 1
            self._total_objects += record.object_count

    def record_fps(self, record: FPSRecord) -> None:
        """Add an FPS measurement."""
        with self._lock:
            self._fps_records.append(record)

    def record_resources(self, snapshot: SystemResourceSnapshot) -> None:
        """Add a system resource snapshot."""
        with self._lock:
            self._resource_snapshots.append(snapshot)

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def latest_fps(self) -> Optional[FPSRecord]:
        """Return the most recent FPS record, or None."""
        with self._lock:
            return self._fps_records[-1] if self._fps_records else None

    def latest_resources(self) -> Optional[SystemResourceSnapshot]:
        """Return the most recent resource snapshot, or None."""
        with self._lock:
            return self._resource_snapshots[-1] if self._resource_snapshots else None

    def latest_pipeline(self) -> Optional[PipelineTimingRecord]:
        """Return the most recent pipeline timing record, or None."""
        with self._lock:
            return self._pipeline_records[-1] if self._pipeline_records else None

    def pipeline_history(self, n: int = 60) -> List[PipelineTimingRecord]:
        """Return the last *n* pipeline records (oldest first)."""
        with self._lock:
            records = list(self._pipeline_records)
        return records[-n:] if len(records) > n else records

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def pipeline_stats(self) -> Dict[str, Any]:
        """
        Compute descriptive statistics over all stored pipeline records.

        Returns
        -------
        dict with keys:
            count, avg_ms, median_ms, min_ms, max_ms, avg_fps,
            avg_objects_per_frame, detection_method_counts
        """
        with self._lock:
            records = list(self._pipeline_records)

        if not records:
            return {
                "count": 0,
                "avg_ms": 0.0,
                "median_ms": 0.0,
                "min_ms": 0.0,
                "max_ms": 0.0,
                "avg_fps": 0.0,
                "avg_objects_per_frame": 0.0,
                "detection_method_counts": {},
            }

        durations = [r.total_duration_ms for r in records]
        avg_ms = statistics.mean(durations)
        avg_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

        method_counts: Dict[str, int] = {}
        total_objects = 0
        for r in records:
            method_counts[r.detection_method] = method_counts.get(r.detection_method, 0) + 1
            total_objects += r.object_count

        return {
            "count": len(records),
            "avg_ms": round(avg_ms, 3),
            "median_ms": round(statistics.median(durations), 3),
            "min_ms": round(min(durations), 3),
            "max_ms": round(max(durations), 3),
            "avg_fps": round(avg_fps, 2),
            "avg_objects_per_frame": round(total_objects / len(records), 2),
            "detection_method_counts": method_counts,
        }

    def resource_stats(self) -> Dict[str, Any]:
        """
        Compute descriptive statistics over all stored resource snapshots.

        Returns
        -------
        dict with keys:
            count, avg_cpu_percent, avg_memory_rss_mb,
            max_cpu_percent, max_memory_rss_mb,
            gpu_available
        """
        with self._lock:
            snapshots = list(self._resource_snapshots)

        if not snapshots:
            return {
                "count": 0,
                "avg_cpu_percent": 0.0,
                "avg_memory_rss_mb": 0.0,
                "max_cpu_percent": 0.0,
                "max_memory_rss_mb": 0.0,
                "gpu_available": False,
            }

        cpu_pcts = [s.cpu.overall_percent for s in snapshots]
        mem_rss = [s.memory.process_rss_mb for s in snapshots]
        gpu_available = any(s.gpu.available for s in snapshots)

        return {
            "count": len(snapshots),
            "avg_cpu_percent": round(statistics.mean(cpu_pcts), 1),
            "avg_memory_rss_mb": round(statistics.mean(mem_rss), 1),
            "max_cpu_percent": round(max(cpu_pcts), 1),
            "max_memory_rss_mb": round(max(mem_rss), 1),
            "gpu_available": gpu_available,
        }

    def get_summary(self) -> Dict[str, Any]:
        """
        Return a full summary dict combining pipeline and resource stats.

        Suitable for display in the GUI or for structured logging.
        """
        session_seconds = time.time() - self._session_start
        with self._lock:
            total_frames = self._total_frames
            total_objects = self._total_objects
            latest_fps = self._fps_records[-1] if self._fps_records else None
            latest_snap = self._resource_snapshots[-1] if self._resource_snapshots else None

        summary: Dict[str, Any] = {
            "session_seconds": round(session_seconds, 1),
            "total_frames_processed": total_frames,
            "total_objects_detected": total_objects,
            "pipeline": self.pipeline_stats(),
            "resources": self.resource_stats(),
        }

        if latest_fps is not None:
            summary["current_fps"] = latest_fps.current_fps
            summary["average_fps"] = latest_fps.average_fps
        else:
            summary["current_fps"] = 0.0
            summary["average_fps"] = 0.0

        if latest_snap is not None:
            summary["cpu_percent"] = latest_snap.cpu.overall_percent
            summary["memory_rss_mb"] = latest_snap.memory.process_rss_mb
            summary["gpu_available"] = latest_snap.gpu.available
        else:
            summary["cpu_percent"] = 0.0
            summary["memory_rss_mb"] = 0.0
            summary["gpu_available"] = False

        return summary

    def reset(self) -> None:
        """Clear all stored metrics and reset counters."""
        with self._lock:
            self._pipeline_records.clear()
            self._fps_records.clear()
            self._resource_snapshots.clear()
            self._total_frames = 0
            self._total_objects = 0
            self._session_start = time.time()

    def __repr__(self) -> str:
        with self._lock:
            n_pipeline = len(self._pipeline_records)
            n_fps = len(self._fps_records)
            n_res = len(self._resource_snapshots)
        return (
            f"MetricsCollector("
            f"pipeline={n_pipeline}, fps={n_fps}, resources={n_res}, "
            f"max={self._max})"
        )
