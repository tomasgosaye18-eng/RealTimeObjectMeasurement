"""
Tests for the Phase 11 PerformanceMonitor and SystemMonitor.
"""

import time

import pytest

from src.monitoring.performance_monitor import PerformanceMonitor
from src.monitoring.system_monitor import SystemMonitor
from src.monitoring.monitoring_models import CPUMetrics, GPUMetrics


# ---------------------------------------------------------------------------
# PerformanceMonitor
# ---------------------------------------------------------------------------

class TestPerformanceMonitor:

    def test_stage_timing_measures(self):
        pm = PerformanceMonitor(enabled=True)
        with pm.stage("sleep") as rec:
            time.sleep(0.02)
        assert rec.success is True
        assert rec.duration_ms >= 15.0
        assert rec.duration_ms < 500.0

    def test_stage_timing_records_error(self):
        pm = PerformanceMonitor(enabled=True)
        with pytest.raises(ValueError):
            with pm.stage("boom") as rec:
                raise ValueError("x")
        assert rec.success is False
        assert rec.error_message == "x"

    def test_stage_disabled_is_noop(self):
        pm = PerformanceMonitor(enabled=False)
        with pm.stage("x") as rec:
            time.sleep(0.01)
        # No exception, record left at 0
        assert rec.duration_ms == 0.0

    def test_disabled_monitor_has_no_overhead_effect(self):
        pm = PerformanceMonitor(enabled=False)
        pm.start()
        assert pm._sampler_thread is None
        pm.stop()

    def test_pipeline_run_records(self):
        pm = PerformanceMonitor(enabled=True)
        with pm.pipeline_run(detection_method="contour") as run:
            with pm.stage("preprocessing"):
                time.sleep(0.01)
            with pm.stage("detection"):
                time.sleep(0.01)
            run.record.object_count = 2
        assert run.record.total_duration_ms > 15.0
        assert len(run.record.stages) == 2
        assert run.record.object_count == 2
        # Stored in collector
        assert pm.collector.latest_pipeline() is not None
        assert pm.collector.latest_pipeline().frame_id == run.record.frame_id

    def test_frame_id_increments(self):
        pm = PerformanceMonitor()
        a, b = pm.next_frame_id(), pm.next_frame_id()
        assert b == a + 1

    def test_fps_tracking(self):
        pm = PerformanceMonitor(enabled=True)
        for _ in range(5):
            pm.frame_processed()
            time.sleep(0.01)
        fps = pm.get_fps_record()
        assert fps.current_fps > 0
        assert fps.average_fps > 0

    def test_fps_reset(self):
        pm = PerformanceMonitor(enabled=True)
        for _ in range(3):
            pm.frame_processed()
        pm.reset_fps()
        assert pm.get_fps_record().current_fps == 0.0

    def test_snapshot(self):
        pm = PerformanceMonitor(enabled=True, interval_seconds=0.1)
        pm.start()
        time.sleep(0.3)
        snap = pm.get_snapshot()
        pm.stop()
        assert snap.monitoring_enabled is True
        assert snap.resources.cpu.core_count_logical >= 1
        assert snap.fps is not None

    def test_start_stop_sampler(self):
        pm = PerformanceMonitor(enabled=True, interval_seconds=0.1)
        pm.start()
        assert pm._sampler_thread is not None and pm._sampler_thread.is_alive()
        time.sleep(0.25)
        pm.stop()
        assert pm._sampler_thread is None or not pm._sampler_thread.is_alive()
        # Collector should have received snapshots
        assert pm.collector.latest_resources() is not None

    def test_context_manager(self):
        with PerformanceMonitor(enabled=True, interval_seconds=0.1) as pm:
            time.sleep(0.15)
        assert pm._sampler_thread is None or not pm._sampler_thread.is_alive()


# ---------------------------------------------------------------------------
# SystemMonitor
# ---------------------------------------------------------------------------

class TestSystemMonitor:

    def test_cpu_metrics(self):
        sm = SystemMonitor()
        cpu = sm.get_cpu_metrics()
        assert isinstance(cpu, CPUMetrics)
        assert cpu.core_count_logical >= 1
        # psutil is installed in this environment
        assert SystemMonitor.psutil_available() is True

    def test_memory_metrics(self):
        sm = SystemMonitor()
        mem = sm.get_memory_metrics()
        # With psutil the numbers must be positive
        assert mem.system_total_mb > 0
        assert mem.process_rss_mb > 0

    def test_gpu_metrics_no_fabrication(self):
        """
        GPU metrics must never be fabricated.  On this machine either
        a real GPU is reported (available=True with a name) or the
        unavailable sentinel (available=False) is returned.
        """
        sm = SystemMonitor()
        gpu = sm.get_gpu_metrics()
        assert isinstance(gpu, GPUMetrics)
        if not gpu.available:
            assert gpu.device_name == ""
            assert gpu.utilization_percent == 0.0
            assert gpu.memory_total_mb == 0.0
        else:
            assert gpu.device_name != ""

    def test_snapshot(self):
        sm = SystemMonitor()
        snap = sm.get_snapshot()
        assert snap.cpu.timestamp == snap.memory.timestamp == snap.gpu.timestamp

    def test_capabilities(self):
        sm = SystemMonitor()
        caps = sm.get_capabilities()
        assert "psutil" in caps and "cuda_gpu" in caps
        assert caps["psutil"] is True
