"""
src.monitoring
===============
Phase 11 — performance, resource, and health monitoring.

Public API
----------
PerformanceMonitor
    Stage timing, FPS tracking, background resource sampling.
SystemMonitor
    CPU / memory / GPU measurement with graceful degradation.
PipelineMonitor
    Instruments the CV processing stages with timing metadata.
MetricsCollector
    Rolling store for all monitoring metrics.
HealthChecker
    Structured environment and component health checks.
"""

from src.monitoring.metrics_collector import MetricsCollector
from src.monitoring.performance_monitor import PerformanceMonitor
from src.monitoring.pipeline_monitor import PipelineMonitor
from src.monitoring.system_monitor import SystemMonitor
from src.monitoring.health_checker import HealthChecker
from src.monitoring.monitoring_models import (
    CPUMetrics,
    FPSRecord,
    GPUMetrics,
    HealthCheckItem,
    HealthStatus,
    MemoryMetrics,
    PipelineTimingRecord,
    PerformanceSnapshot,
    StageTimingRecord,
    SystemHealthReport,
    SystemResourceSnapshot,
)

__all__ = [
    # Monitors
    "PerformanceMonitor",
    "SystemMonitor",
    "PipelineMonitor",
    "MetricsCollector",
    "HealthChecker",
    # Models
    "CPUMetrics",
    "FPSRecord",
    "GPUMetrics",
    "HealthCheckItem",
    "HealthStatus",
    "MemoryMetrics",
    "PipelineTimingRecord",
    "PerformanceSnapshot",
    "StageTimingRecord",
    "SystemHealthReport",
    "SystemResourceSnapshot",
]
