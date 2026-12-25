"""
utils subpackage
----------------
Shared utility functions and helpers used across all subpackages.

Public surface
--------------
    from src.utils.logger import configure_logging, get_logger
    from src.utils.environment import run_all_checks, check_package, CheckResult
"""

from src.utils.logger import configure_logging, get_logger
from src.utils.environment import (
    CheckResult,
    EnvironmentReport,
    check_directories,
    check_package,
    check_python_version,
    run_all_checks,
)

__all__ = [
    # Logging
    "configure_logging",
    "get_logger",
    # Environment checks
    "CheckResult",
    "EnvironmentReport",
    "check_directories",
    "check_package",
    "check_python_version",
    "run_all_checks",
]
