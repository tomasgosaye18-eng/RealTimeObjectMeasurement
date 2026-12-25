"""
Tests for the Phase 11 HealthChecker.
"""

import pytest

from src.monitoring.health_checker import HealthChecker
from src.monitoring.monitoring_models import HealthStatus


class TestHealthChecker:

    def test_python_check_healthy(self):
        hc = HealthChecker()
        item = hc.check_python()
        assert item.status == HealthStatus.HEALTHY
        assert "Python" in item.message

    def test_opencv_check(self):
        hc = HealthChecker()
        item = hc.check_opencv()
        assert item.status == HealthStatus.HEALTHY
        assert item.name == "opencv"

    def test_pyside6_check(self):
        hc = HealthChecker()
        item = hc.check_pyside6()
        assert item.status == HealthStatus.HEALTHY

    def test_yolo_model_missing_is_warning_not_error(self):
        """Missing YOLO weights must be a warning — contour detection still works."""
        hc = HealthChecker()
        item = hc.check_yolo_model()
        assert item.status in (HealthStatus.WARNING, HealthStatus.HEALTHY)

    def test_gpu_missing_is_unavailable_not_error(self):
        """A CPU-only machine must not report GPU as an error."""
        hc = HealthChecker()
        item = hc.check_gpu()
        assert item.status in (HealthStatus.UNAVAILABLE, HealthStatus.HEALTHY)

    def test_camera_probe_disabled(self):
        hc = HealthChecker(check_camera=False)
        item = hc.check_camera()
        assert item.status == HealthStatus.UNAVAILABLE

    def test_output_directories(self):
        hc = HealthChecker()
        items = hc.check_output_directories()
        assert len(items) >= 5
        for it in items:
            assert it.status == HealthStatus.HEALTHY

    def test_calibration_check(self):
        hc = HealthChecker()
        item = hc.check_calibration_profiles()
        # Existing profiles → healthy; none → warning (never error)
        assert item.status in (HealthStatus.HEALTHY, HealthStatus.WARNING)

    def test_database_not_initialized(self):
        hc = HealthChecker(database_manager=None)
        item = hc.check_database()
        assert item.status == HealthStatus.UNAVAILABLE

    def test_full_report(self):
        hc = HealthChecker()
        report = hc.run_full_check()
        assert len(report.items) >= 10
        # Overall should never be ERROR on a working dev machine
        assert report.overall_status in (
            HealthStatus.HEALTHY,
            HealthStatus.WARNING,
        )
        d = report.as_dict()
        assert "overall_status" in d and "items" in d
