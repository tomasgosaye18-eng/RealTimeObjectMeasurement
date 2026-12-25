"""
Tests for the Phase 11 monitoring module — MetricsCollector and models.
"""

import time

import pytest

from src.monitoring.metrics_collector import MetricsCollector
from src.monitoring.monitoring_models import (
    CPUMetrics,
    FPSRecord,
    GPUMetrics,
    HealthCheckItem,
    HealthStatus,
    MemoryMetrics,
    PipelineTimingRecord,
    StageTimingRecord,
    SystemHealthReport,
    SystemResourceSnapshot,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_pipeline_record(frame_id: int, duration_ms: float = 20.0,
                         method: str = "contour", objects: int = 2) -> PipelineTimingRecord:
    return PipelineTimingRecord(
        frame_id=frame_id,
        total_duration_ms=duration_ms,
        detection_method=method,
        object_count=objects,
        stages=[
            StageTimingRecord("preprocessing", 5.0),
            StageTimingRecord("segmentation", 6.0),
            StageTimingRecord("contour_detection", 9.0),
        ],
    )


def make_snapshot(cpu_pct: float = 10.0, rss_mb: float = 50.0,
                 gpu: bool = False) -> SystemResourceSnapshot:
    return SystemResourceSnapshot(
        cpu=CPUMetrics(overall_percent=cpu_pct, process_percent=5.0,
                        core_count_logical=8, core_count_physical=4),
        memory=MemoryMetrics(system_total_mb=8000, system_available_mb=4000,
                             system_used_percent=50, process_rss_mb=rss_mb,
                             process_vms_mb=200.0),
        gpu=GPUMetrics(available=gpu),
    )


# ---------------------------------------------------------------------------
# MetricsCollector
# ---------------------------------------------------------------------------

class TestMetricsCollector:

    def test_record_pipeline(self):
        c = MetricsCollector()
        c.record_pipeline(make_pipeline_record(1))
        c.record_pipeline(make_pipeline_record(2))
        assert c.latest_pipeline().frame_id == 2

    def test_pipeline_stats(self):
        c = MetricsCollector()
        for i in range(5):
            c.record_pipeline(make_pipeline_record(i, duration_ms=10.0 * (i + 1)))
        stats = c.pipeline_stats()
        assert stats["count"] == 5
        assert stats["min_ms"] == pytest.approx(10.0, abs=0.01)
        assert stats["max_ms"] == pytest.approx(50.0, abs=0.01)
        assert stats["avg_ms"] == pytest.approx(30.0, abs=0.01)
        # 1000 / 30 = 33.3 FPS
        assert stats["avg_fps"] == pytest.approx(1000.0 / 30.0, rel=0.01)

    def test_resource_stats(self):
        c = MetricsCollector()
        for pct in (10.0, 20.0, 30.0):
            c.record_resources(make_snapshot(cpu_pct=pct))
        stats = c.resource_stats()
        assert stats["count"] == 3
        assert stats["avg_cpu_percent"] == pytest.approx(20.0, abs=0.1)
        assert stats["max_cpu_percent"] == pytest.approx(30.0, abs=0.1)
        assert stats["gpu_available"] is False

    def test_rolling_history_bounded(self):
        c = MetricsCollector(max_history=3)
        for i in range(10):
            c.record_fps(FPSRecord(current_fps=float(i), average_fps=float(i)))
        # Only the newest 3 remain
        fps_records = c.latest_fps()
        assert fps_records.current_fps == 9.0

    def test_get_summary(self):
        c = MetricsCollector()
        c.record_pipeline(make_pipeline_record(1, objects=3))
        c.record_fps(FPSRecord(current_fps=15.0, average_fps=14.0))
        c.record_resources(make_snapshot(cpu_pct=12.5, rss_mb=77.0))
        s = c.get_summary()
        assert s["total_frames_processed"] == 1
        assert s["total_objects_detected"] == 3
        assert s["current_fps"] == 15.0
        assert s["cpu_percent"] == 12.5
        assert s["memory_rss_mb"] == pytest.approx(77.0, abs=0.1)

    def test_reset(self):
        c = MetricsCollector()
        c.record_pipeline(make_pipeline_record(1))
        c.reset()
        assert c.pipeline_stats()["count"] == 0
        assert c.get_summary()["total_frames_processed"] == 0

    def test_invalid_max_history(self):
        with pytest.raises(ValueError):
            MetricsCollector(max_history=0)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class TestMonitoringModels:

    def test_stage_record_defaults(self):
        r = StageTimingRecord(stage_name="x", duration_ms=1.5)
        assert r.success is True
        assert r.error_message is None
        d = r.as_dict()
        assert d["stage_name"] == "x"

    def test_pipeline_record_stage_duration(self):
        rec = make_pipeline_record(1)
        assert rec.stage_duration("segmentation") == 6.0
        assert rec.stage_duration("nonexistent") is None

    def test_health_report_overall(self):
        report = SystemHealthReport()
        report.add(HealthCheckItem("a", HealthStatus.HEALTHY, "ok"))
        report.add(HealthCheckItem("b", HealthStatus.WARNING, "hmm"))
        assert report.overall_status == HealthStatus.WARNING
        report.add(HealthCheckItem("c", HealthStatus.ERROR, "bad"))
        assert report.overall_status == HealthStatus.ERROR

    def test_health_report_unavailable_not_error(self):
        """A missing optional GPU must not drag overall status to error."""
        report = SystemHealthReport()
        report.add(HealthCheckItem("gpu", HealthStatus.UNAVAILABLE, "cpu only"))
        report.add(HealthCheckItem("cpu", HealthStatus.HEALTHY, "fine"))
        assert report.overall_status == HealthStatus.HEALTHY

    def test_health_report_get_item(self):
        report = SystemHealthReport()
        report.add(HealthCheckItem("db", HealthStatus.HEALTHY, "ok"))
        assert report.get_item("db").message == "ok"
        assert report.get_item("nope") is None

    def test_gpu_metrics_unavailable_defaults(self):
        g = GPUMetrics(available=False)
        assert g.as_dict()["utilization_percent"] == 0.0
        assert g.device_name == ""
