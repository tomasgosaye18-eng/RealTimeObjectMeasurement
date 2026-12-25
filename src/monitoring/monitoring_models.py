"""
monitoring/monitoring_models.py
================================
Pure-data models (dataclasses) for Phase 11 performance and system
monitoring.  No GUI, no Qt, no CV dependencies.

All timestamps are Unix epoch floats (``time.time()``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class HealthStatus(str, Enum):
    """Overall status for a single health-check item."""

    HEALTHY = "healthy"
    """Component is fully functional."""

    WARNING = "warning"
    """Component is functional but a non-critical issue was found."""

    UNAVAILABLE = "unavailable"
    """Optional component is simply not present in this environment."""

    ERROR = "error"
    """Component is present but broken or unreachable."""

    def __str__(self) -> str:  # pragma: no cover
        return self.value


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

@dataclass
class StageTimingRecord:
    """
    Elapsed time for a named processing stage in one pipeline run.

    Attributes
    ----------
    stage_name : str
        Human-readable stage identifier (e.g. ``"preprocessing"``).
    duration_ms : float
        Wall-clock duration in milliseconds.
    success : bool
        Whether the stage completed without an exception.
    error_message : Optional[str]
        Exception message when ``success`` is False.
    timestamp : float
        Unix timestamp when the stage started.
    """

    stage_name: str
    duration_ms: float
    success: bool = True
    error_message: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "duration_ms": round(self.duration_ms, 3),
            "success": self.success,
            "error_message": self.error_message,
            "timestamp": self.timestamp,
        }


@dataclass
class PipelineTimingRecord:
    """
    Timing summary for a complete pipeline run (all stages).

    Attributes
    ----------
    frame_id : int
        Sequential identifier for the frame / image processed.
    total_duration_ms : float
        End-to-end wall-clock time for the whole run.
    stages : List[StageTimingRecord]
        Per-stage breakdowns.
    detection_method : str
        ``"contour"`` or ``"yolo"``.
    object_count : int
        Number of objects detected.
    timestamp : float
        Unix timestamp at pipeline entry.
    """

    frame_id: int
    total_duration_ms: float
    stages: List[StageTimingRecord] = field(default_factory=list)
    detection_method: str = "contour"
    object_count: int = 0
    timestamp: float = field(default_factory=time.time)

    def stage_duration(self, name: str) -> Optional[float]:
        """Return the duration of *name* in ms, or None if not found."""
        for s in self.stages:
            if s.stage_name == name:
                return s.duration_ms
        return None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "detection_method": self.detection_method,
            "object_count": self.object_count,
            "timestamp": self.timestamp,
            "stages": [s.as_dict() for s in self.stages],
        }


# ---------------------------------------------------------------------------
# FPS
# ---------------------------------------------------------------------------

@dataclass
class FPSRecord:
    """
    Instantaneous and rolling-average FPS.

    Attributes
    ----------
    current_fps : float
        FPS measured over the most recent window.
    average_fps : float
        Lifetime (session) average FPS.
    window_seconds : float
        Duration of the rolling window in seconds.
    timestamp : float
        Unix timestamp of this measurement.
    """

    current_fps: float
    average_fps: float
    window_seconds: float = 1.0
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "current_fps": round(self.current_fps, 2),
            "average_fps": round(self.average_fps, 2),
            "window_seconds": self.window_seconds,
            "timestamp": self.timestamp,
        }


# ---------------------------------------------------------------------------
# System resources
# ---------------------------------------------------------------------------

@dataclass
class CPUMetrics:
    """
    CPU utilization snapshot.

    All fields are expressed as percentages (0–100) unless noted.

    Attributes
    ----------
    overall_percent : float
        System-wide CPU utilization.
    process_percent : float
        CPU utilization of the current process.
    core_count_logical : int
        Number of logical CPU cores.
    core_count_physical : int
        Number of physical CPU cores.
    timestamp : float
        Unix timestamp of this snapshot.
    """

    overall_percent: float
    process_percent: float
    core_count_logical: int = 1
    core_count_physical: int = 1
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "overall_percent": round(self.overall_percent, 1),
            "process_percent": round(self.process_percent, 1),
            "core_count_logical": self.core_count_logical,
            "core_count_physical": self.core_count_physical,
            "timestamp": self.timestamp,
        }


@dataclass
class MemoryMetrics:
    """
    System and process memory snapshot.

    Attributes
    ----------
    system_total_mb : float
        Total installed RAM in MB.
    system_available_mb : float
        Available RAM in MB.
    system_used_percent : float
        System-wide RAM utilization (0–100).
    process_rss_mb : float
        Resident Set Size of the current process in MB.
    process_vms_mb : float
        Virtual Memory Size of the current process in MB.
    timestamp : float
        Unix timestamp.
    """

    system_total_mb: float
    system_available_mb: float
    system_used_percent: float
    process_rss_mb: float
    process_vms_mb: float
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "system_total_mb": round(self.system_total_mb, 1),
            "system_available_mb": round(self.system_available_mb, 1),
            "system_used_percent": round(self.system_used_percent, 1),
            "process_rss_mb": round(self.process_rss_mb, 1),
            "process_vms_mb": round(self.process_vms_mb, 1),
            "timestamp": self.timestamp,
        }


@dataclass
class GPUMetrics:
    """
    GPU utilization snapshot.

    When no GPU is available ``available`` is False and all numeric
    fields are 0.0 — the caller must check ``available`` before using
    the values.

    Attributes
    ----------
    available : bool
        True when at least one CUDA / ROCM GPU was detected.
    device_name : str
        Human-readable GPU name (empty string when unavailable).
    utilization_percent : float
        GPU compute utilization (0–100).
    memory_used_mb : float
        GPU memory in use (MB).
    memory_total_mb : float
        Total GPU memory (MB).
    timestamp : float
        Unix timestamp.
    """

    available: bool
    device_name: str = ""
    utilization_percent: float = 0.0
    memory_used_mb: float = 0.0
    memory_total_mb: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "device_name": self.device_name,
            "utilization_percent": round(self.utilization_percent, 1),
            "memory_used_mb": round(self.memory_used_mb, 1),
            "memory_total_mb": round(self.memory_total_mb, 1),
            "timestamp": self.timestamp,
        }


@dataclass
class SystemResourceSnapshot:
    """
    Aggregated system resources at one point in time.

    Attributes
    ----------
    cpu : CPUMetrics
    memory : MemoryMetrics
    gpu : GPUMetrics
    timestamp : float
        Unix timestamp (same as constituent fields for alignment).
    """

    cpu: CPUMetrics
    memory: MemoryMetrics
    gpu: GPUMetrics
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "cpu": self.cpu.as_dict(),
            "memory": self.memory.as_dict(),
            "gpu": self.gpu.as_dict(),
        }


# ---------------------------------------------------------------------------
# Health checks
# ---------------------------------------------------------------------------

@dataclass
class HealthCheckItem:
    """
    Result of a single component health check.

    Attributes
    ----------
    name : str
        Component name (e.g. ``"database"``, ``"opencv"``).
    status : HealthStatus
        Result status.
    message : str
        Human-readable description.
    detail : Optional[str]
        Technical detail (version string, error trace, etc.).
    """

    name: str
    status: HealthStatus
    message: str
    detail: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "message": self.message,
            "detail": self.detail,
        }


@dataclass
class SystemHealthReport:
    """
    Aggregated system health across all checked components.

    Attributes
    ----------
    items : List[HealthCheckItem]
        Individual component results.
    overall_status : HealthStatus
        Worst status across all *non-unavailable* items.
    timestamp : float
        Unix timestamp when the check was performed.
    """

    items: List[HealthCheckItem] = field(default_factory=list)
    overall_status: HealthStatus = HealthStatus.HEALTHY
    timestamp: float = field(default_factory=time.time)

    def add(self, item: HealthCheckItem) -> None:
        """Add *item* and update ``overall_status``."""
        self.items.append(item)
        self._refresh_overall()

    def _refresh_overall(self) -> None:
        """Recompute overall status from current items."""
        priority = [
            HealthStatus.ERROR,
            HealthStatus.WARNING,
            HealthStatus.HEALTHY,
            HealthStatus.UNAVAILABLE,
        ]
        for status in priority:
            if any(i.status == status for i in self.items):
                self.overall_status = status
                return
        self.overall_status = HealthStatus.HEALTHY

    def get_item(self, name: str) -> Optional[HealthCheckItem]:
        """Return the first item with matching *name*, or None."""
        for item in self.items:
            if item.name == name:
                return item
        return None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status.value,
            "timestamp": self.timestamp,
            "items": [i.as_dict() for i in self.items],
        }


# ---------------------------------------------------------------------------
# Aggregate performance snapshot
# ---------------------------------------------------------------------------

@dataclass
class PerformanceSnapshot:
    """
    A single point-in-time view of all monitored performance data.

    Attributes
    ----------
    fps : FPSRecord
    resources : SystemResourceSnapshot
    last_pipeline : Optional[PipelineTimingRecord]
        Most recent pipeline run, or None if no run has completed yet.
    monitoring_enabled : bool
    timestamp : float
    """

    fps: FPSRecord
    resources: SystemResourceSnapshot
    last_pipeline: Optional[PipelineTimingRecord] = None
    monitoring_enabled: bool = True
    timestamp: float = field(default_factory=time.time)

    def as_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "monitoring_enabled": self.monitoring_enabled,
            "timestamp": self.timestamp,
            "fps": self.fps.as_dict(),
            "resources": self.resources.as_dict(),
        }
        if self.last_pipeline is not None:
            d["last_pipeline"] = self.last_pipeline.as_dict()
        return d
