"""
src/utils/logger.py
===================
Centralized logging configuration for the Real-Time Object Detection
and Measurement system.

Design principles
-----------------
* One call to ``configure_logging()`` sets up the root logger for the
  whole application.  Subsequent calls are idempotent — handlers are
  never duplicated.
* All modules obtain their own child logger via ``get_logger(__name__)``.
  Child loggers inherit the root configuration automatically.
* Two handlers are attached to the root logger:
    - StreamHandler  → coloured, human-readable output in the terminal.
    - RotatingFileHandler → persistent log file in the configured log directory.

Usage
-----
    # At application startup (call once):
    from src.utils.logger import configure_logging
    configure_logging()

    # In every module:
    from src.utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Module loaded.")
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# ANSI colour codes for terminal output (gracefully disabled on Windows
# consoles that do not support them)
# ---------------------------------------------------------------------------

_COLOURS: dict[int, str] = {
    logging.DEBUG:    "\033[36m",   # Cyan
    logging.INFO:     "\033[32m",   # Green
    logging.WARNING:  "\033[33m",   # Yellow
    logging.ERROR:    "\033[31m",   # Red
    logging.CRITICAL: "\033[35m",   # Magenta
}
_RESET = "\033[0m"

# Maximum size of a single log file before rotation (5 MB)
_MAX_BYTES: int = 5 * 1024 * 1024
# Number of rotated backup files to keep
_BACKUP_COUNT: int = 3

# Internal flag — set to True once the root logger has been configured
_logging_configured: bool = False


# ---------------------------------------------------------------------------
# Coloured terminal formatter
# ---------------------------------------------------------------------------

class _ColouredFormatter(logging.Formatter):
    """Formatter that prepends a level-specific ANSI colour to each line."""

    def format(self, record: logging.LogRecord) -> str:
        colour = _COLOURS.get(record.levelno, "")
        message = super().format(record)
        return f"{colour}{message}{_RESET}" if colour else message


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def configure_logging(
    log_level: int = logging.INFO,
    log_format: str = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
    date_format: str = "%Y-%m-%d %H:%M:%S",
    log_file_path: Optional[Path] = None,
) -> None:
    """
    Configure the application-wide root logger.

    This function is **idempotent**: calling it more than once has no effect,
    so it is safe to call at module level or in test fixtures.

    Parameters
    ----------
    log_level : int
        Minimum logging level (e.g. ``logging.INFO``).  Defaults to INFO.
    log_format : str
        ``logging.Formatter`` format string applied to both handlers.
    date_format : str
        ``strftime``-compatible date format for log timestamps.
    log_file_path : Path, optional
        Full path to the log file.  When provided, a
        ``RotatingFileHandler`` is added automatically.  When *None*, file
        logging is skipped (terminal only).
    """
    global _logging_configured

    if _logging_configured:
        return  # Already set up — do nothing to avoid duplicate handlers.

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Remove any handlers that may have been added before this call
    # (e.g. by basicConfig called implicitly elsewhere).
    root_logger.handlers.clear()

    # ------------------------------------------------------------------
    # Handler 1 — Terminal (stdout)
    # ------------------------------------------------------------------
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(log_level)
    stream_handler.setFormatter(
        _ColouredFormatter(fmt=log_format, datefmt=date_format)
    )
    root_logger.addHandler(stream_handler)

    # ------------------------------------------------------------------
    # Handler 2 — Rotating file (optional)
    # ------------------------------------------------------------------
    if log_file_path is not None:
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            filename=log_file_path,
            maxBytes=_MAX_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(
            logging.Formatter(fmt=log_format, datefmt=date_format)
        )
        root_logger.addHandler(file_handler)

    _logging_configured = True

    # Confirm setup using the newly configured logger
    _logger = logging.getLogger(__name__)
    _logger.debug("Logging system initialised (level=%s).", logging.getLevelName(log_level))


def get_logger(name: str) -> logging.Logger:
    """
    Return a named child logger.

    Parameters
    ----------
    name : str
        Typically ``__name__`` of the calling module.

    Returns
    -------
    logging.Logger
        A logger that inherits handlers and level from the root logger.

    Example
    -------
        logger = get_logger(__name__)
        logger.info("Processing started.")
    """
    return logging.getLogger(name)


def reset_logging() -> None:
    """
    Reset the logging configuration flag and clear all root handlers.

    Intended for use in test teardown only — do not call in production code.
    """
    global _logging_configured
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    _logging_configured = False
