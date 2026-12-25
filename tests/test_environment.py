"""
tests/test_environment.py
=========================
Phase 1 environment test suite.

Verifies that every required dependency is importable, that the project
configuration is correct, and that the logging system initialises without
errors.

Run with:
    pytest tests/test_environment.py -v

All tests are independent and do not modify persistent state.  The
logging configuration is reset between tests that touch it so the
idempotency guard in logger.py does not mask failures.
"""

import importlib
import logging
import logging.handlers
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so imports work from any cwd.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=False)
def reset_logging_state():
    """
    Reset the logging configuration before and after each test that uses it.

    This prevents the idempotency flag in configure_logging() from hiding
    failures across test isolation boundaries.
    """
    from src.utils.logger import reset_logging
    reset_logging()
    yield
    reset_logging()


# ===========================================================================
# 1. Python Environment
# ===========================================================================

class TestPythonEnvironment:
    """Verify the Python interpreter meets project requirements."""

    def test_python_version_major(self):
        """Python major version must be 3."""
        assert sys.version_info.major == 3, (
            f"Expected Python 3.x, got {sys.version_info.major}.x"
        )

    def test_python_version_minimum_minor(self):
        """Python minor version must be 10 or higher (3.10+)."""
        assert sys.version_info.minor >= 10, (
            f"Python 3.10+ required; running {sys.version_info.major}."
            f"{sys.version_info.minor}"
        )

    def test_python_version_string_readable(self):
        """sys.version must be a non-empty string."""
        assert isinstance(sys.version, str)
        assert len(sys.version) > 0


# ===========================================================================
# 2. Dependency Imports
# ===========================================================================

class TestDependencyImports:
    """Verify that every Phase 1 library is installed and importable."""

    def test_opencv_import(self):
        """OpenCV (cv2) must be importable."""
        cv2 = importlib.import_module("cv2")
        assert cv2 is not None

    def test_opencv_has_version(self):
        """cv2 must expose a __version__ attribute."""
        cv2 = importlib.import_module("cv2")
        assert hasattr(cv2, "__version__"), "cv2 missing __version__"
        assert isinstance(cv2.__version__, str)

    def test_numpy_import(self):
        """NumPy must be importable."""
        np = importlib.import_module("numpy")
        assert np is not None

    def test_numpy_has_version(self):
        """numpy must expose a __version__ attribute."""
        np = importlib.import_module("numpy")
        assert hasattr(np, "__version__")
        assert isinstance(np.__version__, str)

    def test_numpy_basic_operation(self):
        """NumPy must be functional (basic array creation)."""
        import numpy as np
        arr = np.array([1, 2, 3])
        assert arr.shape == (3,)
        assert arr.sum() == 6

    def test_matplotlib_import(self):
        """Matplotlib must be importable."""
        mpl = importlib.import_module("matplotlib")
        assert mpl is not None

    def test_matplotlib_has_version(self):
        """matplotlib must expose a __version__ attribute."""
        mpl = importlib.import_module("matplotlib")
        assert hasattr(mpl, "__version__")

    def test_pyside6_import(self):
        """PySide6 must be importable."""
        pyside6 = importlib.import_module("PySide6")
        assert pyside6 is not None

    def test_pyside6_has_version(self):
        """PySide6 must expose a __version__ attribute."""
        pyside6 = importlib.import_module("PySide6")
        assert hasattr(pyside6, "__version__")

    def test_dotenv_import(self):
        """python-dotenv must be importable."""
        dotenv = importlib.import_module("dotenv")
        assert dotenv is not None

    def test_pytest_import(self):
        """pytest itself must be importable (meta-check)."""
        pt = importlib.import_module("pytest")
        assert pt is not None


# ===========================================================================
# 3. Project Configuration
# ===========================================================================

class TestProjectConfiguration:
    """Verify the ApplicationSettings singleton is correct."""

    @pytest.fixture(autouse=True)
    def _load_settings(self):
        from config.settings import settings
        self.settings = settings

    def test_settings_importable(self):
        """config.settings module must be importable."""
        from config.settings import settings  # noqa: F401

    def test_app_name_set(self):
        """APP_NAME must be a non-empty string."""
        assert isinstance(self.settings.APP_NAME, str)
        assert len(self.settings.APP_NAME) > 0

    def test_app_version_format(self):
        """APP_VERSION must follow MAJOR.MINOR.PATCH format."""
        parts = self.settings.APP_VERSION.split(".")
        assert len(parts) == 3, f"Version '{self.settings.APP_VERSION}' is not MAJOR.MINOR.PATCH"
        assert all(part.isdigit() for part in parts), (
            f"All version parts must be numeric; got '{self.settings.APP_VERSION}'"
        )

    def test_project_root_is_path(self):
        """PROJECT_ROOT must be a Path object."""
        assert isinstance(self.settings.PROJECT_ROOT, Path)

    def test_project_root_exists(self):
        """PROJECT_ROOT directory must exist on disk."""
        assert self.settings.PROJECT_ROOT.exists(), (
            f"PROJECT_ROOT does not exist: {self.settings.PROJECT_ROOT}"
        )

    def test_project_root_is_absolute(self):
        """PROJECT_ROOT must be an absolute path."""
        assert self.settings.PROJECT_ROOT.is_absolute()

    def test_dataset_dir_is_path(self):
        assert isinstance(self.settings.DATASET_DIR, Path)

    def test_model_dir_is_path(self):
        assert isinstance(self.settings.MODEL_DIR, Path)

    def test_results_dir_is_path(self):
        assert isinstance(self.settings.RESULTS_DIR, Path)

    def test_log_dir_is_path(self):
        assert isinstance(self.settings.LOG_DIR, Path)

    def test_all_dirs_under_project_root(self):
        """All configured directories must be descendants of PROJECT_ROOT."""
        root = self.settings.PROJECT_ROOT
        for directory in self.settings.REQUIRED_DIRS:
            assert str(directory).startswith(str(root)), (
                f"{directory} is outside PROJECT_ROOT {root}"
            )

    def test_default_image_size_tuple(self):
        """DEFAULT_IMAGE_SIZE must be a tuple of two positive integers."""
        size = self.settings.DEFAULT_IMAGE_SIZE
        assert isinstance(size, tuple)
        assert len(size) == 2
        assert all(isinstance(v, int) and v > 0 for v in size)

    def test_default_measurement_unit_set(self):
        """DEFAULT_MEASUREMENT_UNIT must be a non-empty string."""
        assert isinstance(self.settings.DEFAULT_MEASUREMENT_UNIT, str)
        assert len(self.settings.DEFAULT_MEASUREMENT_UNIT) > 0

    def test_log_level_is_integer(self):
        """LOG_LEVEL must resolve to a valid logging integer."""
        assert isinstance(self.settings.LOG_LEVEL, int)
        assert self.settings.LOG_LEVEL in (
            logging.DEBUG, logging.INFO, logging.WARNING,
            logging.ERROR, logging.CRITICAL,
        )

    def test_ensure_directories_creates_dirs(self, tmp_path):
        """ensure_directories() must create any missing required directories."""
        from config.settings import ApplicationSettings

        class _TempSettings(ApplicationSettings):
            PROJECT_ROOT = tmp_path                          # type: ignore[assignment]
            DATASET_DIR  = tmp_path / "datasets"             # type: ignore[assignment]
            MODEL_DIR    = tmp_path / "models"               # type: ignore[assignment]
            RESULTS_DIR  = tmp_path / "results"              # type: ignore[assignment]
            LOG_DIR      = tmp_path / "logs"                 # type: ignore[assignment]
            RESULTS_MEASUREMENTS_DIR = tmp_path / "results" / "measurements"  # type: ignore
            RESULTS_IMAGES_DIR       = tmp_path / "results" / "images"        # type: ignore
            REQUIRED_DIRS = (                                # type: ignore[assignment]
                DATASET_DIR, MODEL_DIR, RESULTS_DIR,
                RESULTS_MEASUREMENTS_DIR, RESULTS_IMAGES_DIR, LOG_DIR,
            )

        temp = _TempSettings()
        temp.ensure_directories()
        for d in temp.REQUIRED_DIRS:
            assert Path(d).exists(), f"Directory was not created: {d}"

    def test_as_dict_returns_dict(self):
        """as_dict() must return a plain dict with expected keys."""
        d = self.settings.as_dict()
        assert isinstance(d, dict)
        for key in ("APP_NAME", "APP_VERSION", "PROJECT_ROOT",
                    "LOG_LEVEL", "DEFAULT_MEASUREMENT_UNIT"):
            assert key in d, f"Key '{key}' missing from as_dict() output"


# ===========================================================================
# 4. Logging System
# ===========================================================================

class TestLoggingSystem:
    """Verify the logging configuration works correctly."""

    def test_configure_logging_runs(self, reset_logging_state):
        """configure_logging() must complete without raising an exception."""
        from src.utils.logger import configure_logging
        configure_logging(log_level=logging.DEBUG)

    def test_root_logger_has_handlers(self, reset_logging_state):
        """After configure_logging(), the root logger must have handlers."""
        from src.utils.logger import configure_logging
        configure_logging(log_level=logging.INFO)
        root = logging.getLogger()
        assert len(root.handlers) > 0

    def test_configure_logging_idempotent(self, reset_logging_state):
        """Calling configure_logging() twice must not duplicate handlers."""
        from src.utils.logger import configure_logging
        configure_logging(log_level=logging.INFO)
        handler_count_first = len(logging.getLogger().handlers)
        configure_logging(log_level=logging.INFO)
        handler_count_second = len(logging.getLogger().handlers)
        assert handler_count_first == handler_count_second, (
            "Duplicate handlers detected after second configure_logging() call"
        )

    def test_get_logger_returns_logger(self, reset_logging_state):
        """get_logger() must return a logging.Logger instance."""
        from src.utils.logger import configure_logging, get_logger
        configure_logging()
        log = get_logger("test.module")
        assert isinstance(log, logging.Logger)

    def test_get_logger_name(self, reset_logging_state):
        """get_logger(name) must return a logger with the correct name."""
        from src.utils.logger import configure_logging, get_logger
        configure_logging()
        log = get_logger("my.test.logger")
        assert log.name == "my.test.logger"

    def test_file_handler_created(self, reset_logging_state, tmp_path):
        """When log_file_path is provided, a file handler must be added."""
        from src.utils.logger import configure_logging
        log_file = tmp_path / "test_app.log"
        configure_logging(log_level=logging.INFO, log_file_path=log_file)
        root = logging.getLogger()
        file_handlers = [
            h for h in root.handlers
            if isinstance(h, logging.handlers.RotatingFileHandler)
        ]
        assert len(file_handlers) == 1, (
            "Expected exactly one RotatingFileHandler when log_file_path is provided"
        )

    def test_log_file_written(self, reset_logging_state, tmp_path):
        """Log records must be written to the specified log file."""
        from src.utils.logger import configure_logging, get_logger
        log_file = tmp_path / "test_output.log"
        configure_logging(log_level=logging.DEBUG, log_file_path=log_file)
        log = get_logger("test.write")
        log.info("Phase 1 test log entry.")
        # Flush all handlers
        for h in logging.getLogger().handlers:
            h.flush()
        assert log_file.exists(), "Log file was not created."
        content = log_file.read_text(encoding="utf-8")
        assert "Phase 1 test log entry." in content

    def test_reset_logging(self, reset_logging_state):
        """reset_logging() must clear all handlers and allow reconfiguration."""
        from src.utils.logger import configure_logging, reset_logging
        configure_logging(log_level=logging.INFO)
        assert len(logging.getLogger().handlers) > 0
        reset_logging()
        assert len(logging.getLogger().handlers) == 0
        # Must be possible to configure again after reset
        configure_logging(log_level=logging.WARNING)
        assert len(logging.getLogger().handlers) > 0


# ===========================================================================
# 5. Environment Check Utilities
# ===========================================================================

class TestEnvironmentCheckUtilities:
    """Verify the helper functions in src/utils/environment.py."""

    def test_check_python_version_pass(self):
        from src.utils.environment import check_python_version
        result = check_python_version(minimum_major=3, minimum_minor=10)
        assert result.passed is True

    def test_check_python_version_fail(self):
        from src.utils.environment import check_python_version
        # Require a future version that cannot possibly be installed yet
        result = check_python_version(minimum_major=99, minimum_minor=0)
        assert result.passed is False

    def test_check_package_pass(self):
        from src.utils.environment import check_package
        result = check_package("sys", display_name="sys (stdlib)")
        assert result.passed is True

    def test_check_package_fail(self):
        from src.utils.environment import check_package
        result = check_package("_nonexistent_package_xyz_")
        assert result.passed is False

    def test_check_directories_creates_missing(self, tmp_path):
        from src.utils.environment import check_directories
        new_dir = tmp_path / "auto_created"
        result = check_directories([new_dir])
        assert result.passed is True
        assert new_dir.exists()

    def test_check_directories_existing(self, tmp_path):
        from src.utils.environment import check_directories
        result = check_directories([tmp_path])
        assert result.passed is True

    def test_run_all_checks_returns_report(self, tmp_path):
        from src.utils.environment import run_all_checks
        report = run_all_checks(required_dirs=[tmp_path])
        assert hasattr(report, "checks")
        assert len(report.checks) > 0

    def test_run_all_checks_all_passed(self, tmp_path):
        """Full check suite must pass in a correctly configured environment."""
        from src.utils.environment import run_all_checks
        report = run_all_checks(required_dirs=[tmp_path])
        failed = [c for c in report.checks if not c.passed]
        assert len(failed) == 0, (
            "Failed checks: " + ", ".join(f"{c.name}: {c.message}" for c in failed)
        )

    def test_environment_report_all_passed_property(self, tmp_path):
        from src.utils.environment import run_all_checks
        report = run_all_checks(required_dirs=[tmp_path])
        # all_passed must match the actual check outcomes
        expected = all(c.passed for c in report.checks)
        assert report.all_passed == expected

    def test_check_result_str_ok(self):
        from src.utils.environment import CheckResult
        r = CheckResult(name="TestLib", passed=True, message="v1.2.3")
        assert "[OK " in str(r) or "[OK]" in str(r)
        assert "TestLib" in str(r)

    def test_check_result_str_fail(self):
        from src.utils.environment import CheckResult
        r = CheckResult(name="TestLib", passed=False, message="not found")
        assert "FAIL" in str(r)
        assert "TestLib" in str(r)
