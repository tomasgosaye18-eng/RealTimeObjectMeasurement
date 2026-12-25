"""
src/utils/environment.py
========================
Environment verification utilities for the Real-Time Object Detection
and Measurement system.

Responsibilities
----------------
* Verify that required Python packages are importable.
* Verify that required project directories exist (and create them if not).
* Provide a structured result type so callers can display or log outcomes
  consistently.

These helpers are intentionally stateless functions — no class required.
"""

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    """Outcome of a single environment check."""

    name: str
    passed: bool
    message: str = ""

    def __str__(self) -> str:
        status = "OK " if self.passed else "FAIL"
        detail = f" — {self.message}" if self.message else ""
        return f"[{status}] {self.name}{detail}"


@dataclass
class EnvironmentReport:
    """Aggregated results from all environment checks."""

    checks: List[CheckResult] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        """True when every check in the report passed."""
        return all(c.passed for c in self.checks)

    @property
    def failed_checks(self) -> List[CheckResult]:
        """Subset of checks that did not pass."""
        return [c for c in self.checks if not c.passed]

    def add(self, result: CheckResult) -> None:
        """Append a single check result."""
        self.checks.append(result)

    def __str__(self) -> str:
        lines = [str(c) for c in self.checks]
        summary = "ALL CHECKS PASSED" if self.all_passed else (
            f"{len(self.failed_checks)} CHECK(S) FAILED"
        )
        lines.append(summary)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def check_python_version(minimum_major: int = 3, minimum_minor: int = 10) -> CheckResult:
    """
    Verify that the running Python interpreter meets the minimum version.

    Parameters
    ----------
    minimum_major : int
        Required major version (default 3).
    minimum_minor : int
        Required minor version (default 10).

    Returns
    -------
    CheckResult
    """
    major, minor = sys.version_info.major, sys.version_info.minor
    version_str = f"{major}.{minor}.{sys.version_info.micro}"

    if (major, minor) >= (minimum_major, minimum_minor):
        return CheckResult(
            name="Python Environment",
            passed=True,
            message=f"Python {version_str}",
        )
    return CheckResult(
        name="Python Environment",
        passed=False,
        message=(
            f"Python {version_str} found; "
            f"{minimum_major}.{minimum_minor}+ required"
        ),
    )


def check_package(import_name: str, display_name: str = "") -> CheckResult:
    """
    Attempt to import *import_name* and return the outcome.

    Parameters
    ----------
    import_name : str
        The module name as used in an ``import`` statement (e.g. ``"cv2"``).
    display_name : str, optional
        Human-readable label shown in the result.  Defaults to *import_name*.

    Returns
    -------
    CheckResult
    """
    label = display_name or import_name
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, "__version__", "version unknown")
        return CheckResult(name=label, passed=True, message=f"v{version}")
    except ImportError as exc:
        return CheckResult(name=label, passed=False, message=str(exc))


def check_directories(directories: tuple | list) -> CheckResult:
    """
    Verify that all required directories exist, creating missing ones.

    Parameters
    ----------
    directories : tuple or list of Path
        Collection of :class:`pathlib.Path` objects that must be present.

    Returns
    -------
    CheckResult
    """
    missing: List[Path] = []
    created: List[Path] = []

    for directory in directories:
        p = Path(directory)
        if not p.exists():
            try:
                p.mkdir(parents=True, exist_ok=True)
                created.append(p)
            except OSError:
                missing.append(p)

    if missing:
        names = ", ".join(str(m) for m in missing)
        return CheckResult(
            name="Project Directories",
            passed=False,
            message=f"Could not create: {names}",
        )

    if created:
        names = ", ".join(d.name for d in created)
        return CheckResult(
            name="Project Directories",
            passed=True,
            message=f"Created missing dirs: {names}",
        )

    return CheckResult(
        name="Project Directories",
        passed=True,
        message="All directories present",
    )


def run_all_checks(required_dirs: tuple | list) -> EnvironmentReport:
    """
    Run the full Phase 1 environment check suite and return a report.

    Checks performed
    ----------------
    1. Python version >= 3.10
    2. OpenCV (cv2)
    3. NumPy
    4. Matplotlib
    5. PySide6
    6. Project directories

    Parameters
    ----------
    required_dirs : tuple or list of Path
        Passed directly to :func:`check_directories`.

    Returns
    -------
    EnvironmentReport
    """
    report = EnvironmentReport()

    report.add(check_python_version(minimum_major=3, minimum_minor=10))
    report.add(check_package("cv2",        display_name="OpenCV"))
    report.add(check_package("numpy",      display_name="NumPy"))
    report.add(check_package("matplotlib", display_name="Matplotlib"))
    report.add(check_package("PySide6",    display_name="PySide6"))
    report.add(check_directories(required_dirs))

    return report
