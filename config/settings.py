"""
config/settings.py
==================
Centralized application configuration for the Real-Time Object Detection
and Measurement system.

All paths are resolved relative to the project root using pathlib, so the
project can be moved or cloned to any machine without path changes.

Usage
-----
    from config.settings import settings
    print(settings.APP_NAME)
    print(settings.LOG_DIR)
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env file (if present) before reading any environment variables.
# This is a no-op when .env does not exist — safe for all environments.
# ---------------------------------------------------------------------------
_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_FILE, override=False)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_dir(env_key: str, default_relative: str, root: Path) -> Path:
    """Return a Path from an env variable or a default relative to *root*."""
    raw = os.getenv(env_key, "")
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else root / p
    return root / default_relative


# ---------------------------------------------------------------------------
# ApplicationSettings
# ---------------------------------------------------------------------------

class ApplicationSettings:
    """
    Single source of truth for all application-level configuration.

    Attributes are intentionally simple typed values — no heavy framework
    required. Settings are read once at import time and shared across the
    entire application via the module-level ``settings`` singleton.
    """

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------
    APP_NAME: str = "Real-Time Object Detection and Measurement"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "An academic Computer Vision project for real-time object detection "
        "and physical measurement using image processing techniques."
    )
    ORGANIZATION: str = "Haramaya University — Computer Science Department"

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------
    APP_ENV: str = os.getenv("APP_ENV", "development")
    # Convenience flags derived from APP_ENV
    IS_DEVELOPMENT: bool = APP_ENV == "development"
    IS_PRODUCTION: bool = APP_ENV == "production"
    IS_TESTING: bool = APP_ENV == "testing"

    # ------------------------------------------------------------------
    # Directory layout
    # All paths are absolute, resolved from the project root.
    # ------------------------------------------------------------------

    # Project root = two levels above this file (config/settings.py → root)
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

    # Core data directories
    DATASET_DIR: Path = _resolve_dir("DATASET_DIR",  "datasets",             PROJECT_ROOT)
    MODEL_DIR:   Path = _resolve_dir("MODEL_DIR",    "models",               PROJECT_ROOT)
    RESULTS_DIR: Path = _resolve_dir("RESULTS_DIR",  "results",              PROJECT_ROOT)
    LOG_DIR:     Path = _resolve_dir("LOG_DIR",      "logs",                 PROJECT_ROOT)

    # Results sub-directories
    RESULTS_MEASUREMENTS_DIR: Path = RESULTS_DIR / "measurements"
    RESULTS_IMAGES_DIR:       Path = RESULTS_DIR / "images"

    # Phase 6 — calibration profiles storage
    CALIBRATION_PROFILES_DIR: Path = RESULTS_DIR / "calibration_profiles"

    # Phase 10 — database, reports, exports
    DATA_DIR:              Path = PROJECT_ROOT / "data"
    DATABASE_PATH:         Path = DATA_DIR / "measurements.db"
    RESULTS_REPORTS_DIR:   Path = RESULTS_DIR / "reports"
    RESULTS_EXPORTS_DIR:   Path = RESULTS_DIR / "exports"
    BENCHMARK_RESULTS_DIR: Path = RESULTS_DIR / "benchmarks"

    # All directories that must exist at runtime
    REQUIRED_DIRS: tuple = (
        DATASET_DIR,
        MODEL_DIR,
        RESULTS_DIR,
        RESULTS_MEASUREMENTS_DIR,
        RESULTS_IMAGES_DIR,
        CALIBRATION_PROFILES_DIR,
        DATA_DIR,
        RESULTS_REPORTS_DIR,
        RESULTS_EXPORTS_DIR,
        BENCHMARK_RESULTS_DIR,
        LOG_DIR,
    )

    # ------------------------------------------------------------------
    # Image / video defaults
    # ------------------------------------------------------------------
    DEFAULT_IMAGE_WIDTH:  int = 640
    DEFAULT_IMAGE_HEIGHT: int = 480
    DEFAULT_IMAGE_SIZE:   tuple = (DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT)

    # Supported image file extensions
    SUPPORTED_IMAGE_EXTENSIONS: tuple = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

    # ------------------------------------------------------------------
    # Camera / video source  (Phase 2 — values only, no implementation)
    # ------------------------------------------------------------------
    CAMERA_INDEX: int = int(os.getenv("CAMERA_INDEX", "0"))
    VIDEO_SOURCE: str = os.getenv("VIDEO_SOURCE", "")  # empty → use camera

    # ------------------------------------------------------------------
    # Measurement defaults
    # ------------------------------------------------------------------
    DEFAULT_MEASUREMENT_UNIT: str  = os.getenv("MEASUREMENT_UNIT", "cm")
    REFERENCE_OBJECT_WIDTH:   float = float(os.getenv("REFERENCE_OBJECT_WIDTH", "2.54"))

    # ------------------------------------------------------------------
    # Logging configuration
    # ------------------------------------------------------------------
    LOG_LEVEL_NAME: str = os.getenv("LOG_LEVEL", "INFO").upper()
    LOG_LEVEL: int = getattr(logging, LOG_LEVEL_NAME, logging.INFO)

    LOG_FORMAT: str = (
        "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
    )
    LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"

    # Log file name (written inside LOG_DIR)
    LOG_FILE_NAME: str = "application.log"

    @property
    def LOG_FILE_PATH(self) -> Path:
        """Full path to the rotating log file."""
        return self.LOG_DIR / self.LOG_FILE_NAME

    # ------------------------------------------------------------------
    # YOLO / deep learning  (Phase 8 — values only, no implementation)
    # ------------------------------------------------------------------
    YOLO_MODEL_PATH:            Path  = PROJECT_ROOT / "models" / "yolov8n.pt"
    YOLO_CONFIDENCE_THRESHOLD:  float = float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", "0.5"))
    YOLO_IOU_THRESHOLD:         float = float(os.getenv("YOLO_IOU_THRESHOLD", "0.45"))
    YOLO_DEVICE:                str   = os.getenv("YOLO_DEVICE", "auto")  # auto|cpu|cuda|mps

    # ------------------------------------------------------------------
    # Phase 11 — monitoring, pipeline, benchmarking configuration
    # ------------------------------------------------------------------

    # Performance / system monitoring
    MONITORING_ENABLED: bool = os.getenv("MONITORING_ENABLED", "1").lower() in ("1", "true", "yes", "on")
    MONITORING_INTERVAL_MS: int = int(os.getenv("MONITORING_INTERVAL_MS", "1000"))
    PERFORMANCE_LOGGING_ENABLED: bool = os.getenv("PERFORMANCE_LOGGING_ENABLED", "0").lower() in ("1", "true", "yes", "on")
    HEALTH_CHECK_INTERVAL_MS: int = int(os.getenv("HEALTH_CHECK_INTERVAL_MS", "5000"))
    METRICS_HISTORY_SIZE: int = int(os.getenv("METRICS_HISTORY_SIZE", "300"))

    # Real-time pipeline
    FRAME_QUEUE_SIZE: int = int(os.getenv("FRAME_QUEUE_SIZE", "3"))
    FRAME_DROP_POLICY: str = os.getenv("FRAME_DROP_POLICY", "drop_oldest")  # drop_oldest | block
    MAX_PROCESSING_WIDTH: int = int(os.getenv("MAX_PROCESSING_WIDTH", "1280"))
    MAX_PROCESSING_HEIGHT: int = int(os.getenv("MAX_PROCESSING_HEIGHT", "720"))
    LIVE_FRAME_SKIP: int = int(os.getenv("LIVE_FRAME_SKIP", "2"))
    CAMERA_THREAD_STOP_TIMEOUT_MS: int = int(os.getenv("CAMERA_THREAD_STOP_TIMEOUT_MS", "3000"))

    # Benchmarking
    BENCHMARK_WARMUP_ITERATIONS: int = int(os.getenv("BENCHMARK_WARMUP_ITERATIONS", "3"))
    BENCHMARK_ITERATIONS: int = int(os.getenv("BENCHMARK_ITERATIONS", "20"))

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def ensure_directories(self) -> None:
        """Create all required runtime directories if they do not already exist."""
        for directory in self.REQUIRED_DIRS:
            directory.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict:
        """Return a plain-dict snapshot of key settings (useful for logging)."""
        return {
            "APP_NAME":               self.APP_NAME,
            "APP_VERSION":            self.APP_VERSION,
            "APP_ENV":                self.APP_ENV,
            "PROJECT_ROOT":           str(self.PROJECT_ROOT),
            "DATASET_DIR":            str(self.DATASET_DIR),
            "MODEL_DIR":              str(self.MODEL_DIR),
            "RESULTS_DIR":            str(self.RESULTS_DIR),
            "LOG_DIR":                str(self.LOG_DIR),
            "CALIBRATION_PROFILES_DIR": str(self.CALIBRATION_PROFILES_DIR),
            "DEFAULT_IMAGE_SIZE":     self.DEFAULT_IMAGE_SIZE,
            "DEFAULT_MEASUREMENT_UNIT": self.DEFAULT_MEASUREMENT_UNIT,
            "LOG_LEVEL":              self.LOG_LEVEL_NAME,
        }

    def __repr__(self) -> str:
        return (
            f"<ApplicationSettings "
            f"app='{self.APP_NAME}' "
            f"version='{self.APP_VERSION}' "
            f"env='{self.APP_ENV}'>"
        )


# ---------------------------------------------------------------------------
# Module-level singleton — import and use directly:
#   from config.settings import settings
# ---------------------------------------------------------------------------
settings = ApplicationSettings()

# Module-level project root, so consumers can do:
#   from config.settings import PROJECT_ROOT
# (kept as a Path alias of the resolved class attribute)
PROJECT_ROOT: Path = settings.PROJECT_ROOT
