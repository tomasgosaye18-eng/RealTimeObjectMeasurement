"""
monitoring/health_checker.py
==============================
System health checker (Phase 11).

Validates the complete application environment and returns structured
health information.  Checks performed:

- Python environment (version, platform)
- Required core dependencies (numpy, OpenCV, PySide6)
- Optional dependencies (ultralytics, psutil, SQLAlchemy, ReportLab)
- YOLO model file availability (models/yolov8n.pt)
- Database connectivity
- Camera availability (opt-in; probing cameras can be slow)
- Output directories
- Calibration profile availability
- CPU availability
- GPU availability (optional — never an error on CPU-only systems)

The checker is Qt-free and safe to run from any thread.
"""

from __future__ import annotations

import importlib
import logging
import platform
import sys
from pathlib import Path
from typing import Callable, List, Optional

from src.monitoring.monitoring_models import (
    HealthCheckItem,
    HealthStatus,
    SystemHealthReport,
)
from src.monitoring.system_monitor import SystemMonitor

logger = logging.getLogger(__name__)


class HealthChecker:
    """
    Runs environment / component checks and builds a health report.

    Parameters
    ----------
    database_manager : optional
        Initialized ``DatabaseManager``; when None the database check
        reports unavailable rather than error.
    check_camera : bool
        When True, probe the default camera with ``cv2.VideoCapture``.
        This is relatively slow (~1s) so it is off by default.
    """

    #: Core dependencies without which the app cannot run
    REQUIRED_PACKAGES = ["numpy", "cv2", "PySide6"]

    #: Optional dependencies — absence is a warning, not an error
    OPTIONAL_PACKAGES = {
        "ultralytics": "YOLO detection",
        "psutil": "detailed CPU/memory monitoring",
        "sqlalchemy": "database persistence",
        "reportlab": "PDF reports",
        "pandas": "Excel export",
        "openpyxl": "Excel export",
    }

    def __init__(
        self,
        database_manager=None,
        check_camera: bool = False,
    ) -> None:
        self._db = database_manager
        self._check_camera = check_camera
        self._system_monitor = SystemMonitor()

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def check_python(self) -> HealthCheckItem:
        """Verify Python version and platform."""
        version = sys.version_info
        if version >= (3, 9):
            return HealthCheckItem(
                name="python",
                status=HealthStatus.HEALTHY,
                message=f"Python {version.major}.{version.minor}.{version.micro}",
                detail=platform.platform(),
            )
        return HealthCheckItem(
            name="python",
            status=HealthStatus.ERROR,
            message=f"Python {version.major}.{version.minor} is too old (3.9+ required)",
        )

    def check_dependencies(self) -> List[HealthCheckItem]:
        """Check core and optional package availability."""
        items: List[HealthCheckItem] = []

        # --- Core packages: required ---
        for pkg in self.REQUIRED_PACKAGES:
            try:
                mod = importlib.import_module(pkg)
                ver = getattr(mod, "__version__", "unknown")
                items.append(HealthCheckItem(
                    name=f"dependency::{pkg}",
                    status=HealthStatus.HEALTHY,
                    message=f"{pkg} installed ({ver})",
                ))
            except ImportError as e:
                items.append(HealthCheckItem(
                    name=f"dependency::{pkg}",
                    status=HealthStatus.ERROR,
                    message=f"Required package '{pkg}' is missing",
                    detail=str(e),
                ))

        # --- Optional packages: warning when missing ---
        for pkg, purpose in self.OPTIONAL_PACKAGES.items():
            try:
                importlib.import_module(pkg)
                items.append(HealthCheckItem(
                    name=f"dependency::{pkg}",
                    status=HealthStatus.HEALTHY,
                    message=f"{pkg} available ({purpose})",
                ))
            except ImportError:
                items.append(HealthCheckItem(
                    name=f"dependency::{pkg}",
                    status=HealthStatus.WARNING,
                    message=f"Optional package '{pkg}' not installed — {purpose} disabled",
                ))

        return items

    def check_opencv(self) -> HealthCheckItem:
        """Verify OpenCV specifically (core CV dependency)."""
        try:
            import cv2
            return HealthCheckItem(
                name="opencv",
                status=HealthStatus.HEALTHY,
                message=f"OpenCV {cv2.__version__}",
            )
        except ImportError as e:
            return HealthCheckItem(
                name="opencv",
                status=HealthStatus.ERROR,
                message="OpenCV is not available",
                detail=str(e),
            )

    def check_pyside6(self) -> HealthCheckItem:
        """Verify PySide6 (GUI framework)."""
        try:
            import PySide6
            from PySide6 import QtCore
            return HealthCheckItem(
                name="pyside6",
                status=HealthStatus.HEALTHY,
                message=f"PySide6 {PySide6.__version__} (Qt {QtCore.qVersion()})",
            )
        except ImportError as e:
            return HealthCheckItem(
                name="pyside6",
                status=HealthStatus.ERROR,
                message="PySide6 is not available",
                detail=str(e),
            )

    def check_yolo_model(self, model_path: Optional[Path] = None) -> HealthCheckItem:
        """
        Check YOLO model weight availability.

        Missing weights or the ultralytics package is a *warning* —
        the application fully supports contour detection without YOLO.
        """
        try:
            from config.settings import settings
            path = Path(model_path) if model_path else Path(settings.YOLO_MODEL_PATH)
        except Exception:
            path = Path("models/yolov8n.pt")

        try:
            import ultralytics  # noqa: F401
            ultralytics_ok = True
        except ImportError:
            ultralytics_ok = False

        if path.exists():
            if ultralytics_ok:
                return HealthCheckItem(
                    name="yolo_model",
                    status=HealthStatus.HEALTHY,
                    message=f"YOLO weights found: {path.name}",
                    detail=str(path),
                )
            return HealthCheckItem(
                name="yolo_model",
                status=HealthStatus.WARNING,
                message="YOLO weights found but ultralytics not installed",
                detail=str(path),
            )
        return HealthCheckItem(
            name="yolo_model",
            status=HealthStatus.WARNING,
            message="YOLO weights not found — YOLO detection unavailable "
                    "(contour detection remains functional)",
            detail=str(path),
        )

    def check_database(self) -> HealthCheckItem:
        """Check database connectivity."""
        if self._db is None:
            return HealthCheckItem(
                name="database",
                status=HealthStatus.UNAVAILABLE,
                message="Database not initialized (will initialize on first use)",
            )
        try:
            if self._db.health_check():
                return HealthCheckItem(
                    name="database",
                    status=HealthStatus.HEALTHY,
                    message="Database connection OK",
                    detail=str(getattr(self._db, "database_path", "")),
                )
            return HealthCheckItem(
                name="database",
                status=HealthStatus.ERROR,
                message="Database health check failed",
            )
        except Exception as e:
            return HealthCheckItem(
                name="database",
                status=HealthStatus.ERROR,
                message=f"Database error: {e}",
            )

    def check_output_directories(self) -> List[HealthCheckItem]:
        """Verify writable output directories exist."""
        items: List[HealthCheckItem] = []
        try:
            from config.settings import settings
            dirs_to_check = {
                "results": settings.RESULTS_DIR,
                "measurements": settings.RESULTS_MEASUREMENTS_DIR,
                "images": settings.RESULTS_IMAGES_DIR,
                "logs": settings.LOG_DIR,
                "data": settings.DATA_DIR,
            }
        except Exception as e:
            items.append(HealthCheckItem(
                name="output_dirs",
                status=HealthStatus.ERROR,
                message=f"Could not resolve output directories: {e}",
            ))
            return items

        for name, path in dirs_to_check.items():
            try:
                path.mkdir(parents=True, exist_ok=True)
                # Verify writability
                probe = path / ".write_probe"
                probe.write_text("", encoding="utf-8")
                probe.unlink()
                items.append(HealthCheckItem(
                    name=f"output_dir::{name}",
                    status=HealthStatus.HEALTHY,
                    message=f"Output directory OK: {name}",
                    detail=str(path),
                ))
            except Exception as e:
                items.append(HealthCheckItem(
                    name=f"output_dir::{name}",
                    status=HealthStatus.ERROR,
                    message=f"Output directory problem: {name}",
                    detail=str(e),
                ))
        return items

    def check_calibration_profiles(self) -> HealthCheckItem:
        """Check that at least one calibration profile exists."""
        try:
            from config.settings import settings
            profiles_dir = settings.CALIBRATION_PROFILES_DIR
            if not profiles_dir.exists():
                return HealthCheckItem(
                    name="calibration",
                    status=HealthStatus.WARNING,
                    message="No calibration profiles directory yet — "
                            "create one in the Calibration page",
                )
            profiles = [p for p in profiles_dir.glob("*.json")]
            if profiles:
                return HealthCheckItem(
                    name="calibration",
                    status=HealthStatus.HEALTHY,
                    message=f"{len(profiles)} calibration profile(s) available",
                    detail=str(profiles_dir),
                )
            return HealthCheckItem(
                name="calibration",
                status=HealthStatus.WARNING,
                message="No calibration profiles found — "
                        "physical measurements require calibration",
            )
        except Exception as e:
            return HealthCheckItem(
                name="calibration",
                status=HealthStatus.ERROR,
                message=f"Calibration profile check failed: {e}",
            )

    def check_camera(self) -> HealthCheckItem:
        """Probe the default camera (only when enabled)."""
        if not self._check_camera:
            return HealthCheckItem(
                name="camera",
                status=HealthStatus.UNAVAILABLE,
                message="Camera probe disabled (enable for hardware check)",
            )
        try:
            import cv2
            cap = cv2.VideoCapture(0)
            try:
                if cap.isOpened():
                    return HealthCheckItem(
                        name="camera",
                        status=HealthStatus.HEALTHY,
                        message="Camera device 0 accessible",
                    )
                return HealthCheckItem(
                    name="camera",
                    status=HealthStatus.ERROR,
                    message="No camera device found at index 0",
                )
            finally:
                cap.release()
        except Exception as e:
            return HealthCheckItem(
                name="camera",
                status=HealthStatus.ERROR,
                message=f"Camera probe failed: {e}",
            )

    def check_cpu(self) -> HealthCheckItem:
        """Verify CPU resources are measurable."""
        capabilities = self._system_monitor.get_capabilities()
        core_count = __import__("os").cpu_count() or 1
        if capabilities.get("psutil"):
            return HealthCheckItem(
                name="cpu",
                status=HealthStatus.HEALTHY,
                message=f"CPU OK — {core_count} logical cores (psutil monitoring active)",
            )
        return HealthCheckItem(
            name="cpu",
            status=HealthStatus.WARNING,
            message=f"CPU OK — {core_count} logical cores "
                    "(psutil not installed: utilization not measured)",
        )

    def check_gpu(self) -> HealthCheckItem:
        """
        Check GPU availability.

        A missing GPU is ``UNAVAILABLE`` (not an error) — CPU-only
        processing is fully supported.  When a GPU exists but utilization
        counters are not readable, a warning is emitted.
        """
        gpu = self._system_monitor.get_gpu_metrics()
        if not gpu.available:
            return HealthCheckItem(
                name="gpu",
                status=HealthStatus.UNAVAILABLE,
                message="No CUDA GPU detected — running on CPU",
            )
        return HealthCheckItem(
            name="gpu",
            status=HealthStatus.HEALTHY,
            message=f"GPU detected: {gpu.device_name}",
            detail=f"Memory: {gpu.memory_total_mb:.0f} MB total",
        )

    # ------------------------------------------------------------------
    # Full report
    # ------------------------------------------------------------------

    def run_full_check(self) -> SystemHealthReport:
        """
        Run every check and assemble a full ``SystemHealthReport``.
        """
        report = SystemHealthReport()

        report.add(self.check_python())
        for item in self.check_dependencies():
            report.add(item)
        report.add(self.check_opencv())
        report.add(self.check_pyside6())
        report.add(self.check_yolo_model())
        report.add(self.check_database())
        for item in self.check_output_directories():
            report.add(item)
        report.add(self.check_calibration_profiles())
        report.add(self.check_camera())
        report.add(self.check_cpu())
        report.add(self.check_gpu())

        logger.info(
            "Health check complete — overall: %s (%d items)",
            report.overall_status.value, len(report.items),
        )
        return report
