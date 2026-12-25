"""
main.py
=======
GUI application entry point for Phase 9.

Launch:
    python -m src.gui.main
    
Preserves compatibility with the existing CLI entry point (main.py).
"""

import sys
import logging
from pathlib import Path

# ------------------------------------------------------------------
# Ensure project root is on sys.path regardless of invocation method
# ------------------------------------------------------------------
_GUI_DIR = Path(__file__).resolve().parent
_SRC_DIR = _GUI_DIR.parent
_PROJECT_ROOT = _SRC_DIR.parent
for _p in (_PROJECT_ROOT, _SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ------------------------------------------------------------------
# Qt environment setup (before QApplication)
# ------------------------------------------------------------------
import os
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")

# ------------------------------------------------------------------
# Project imports
# ------------------------------------------------------------------
try:
    from PySide6.QtWidgets import QApplication, QMessageBox
    from PySide6.QtCore import Qt
except ImportError as e:
    print(f"ERROR: PySide6 is not installed.\n{e}")
    print("Install with: pip install PySide6>=6.6.0")
    sys.exit(1)

try:
    from config.settings import settings
    from src.utils.logger import configure_logging, get_logger
except ImportError as e:
    print(f"ERROR: Could not import project modules: {e}")
    sys.exit(1)


def _initialize_logging() -> logging.Logger:
    """
    Initialize the logging system.
    
    Returns
    -------
    logging.Logger
        Module logger
    """
    configure_logging(
        log_level=settings.LOG_LEVEL,
        log_format=settings.LOG_FORMAT,
        date_format=settings.LOG_DATE_FORMAT,
        log_file_path=settings.LOG_FILE_PATH,
    )
    return get_logger(__name__)


def _check_dependencies() -> bool:
    """
    Verify critical dependencies are available.
    
    Returns
    -------
    bool
        True if all required dependencies are present
    """
    missing = []
    
    try:
        import cv2
    except ImportError:
        missing.append("opencv-python")
    
    try:
        import numpy
    except ImportError:
        missing.append("numpy")
    
    if missing:
        print(f"ERROR: Missing dependencies: {', '.join(missing)}")
        return False
    
    return True


def run_gui() -> int:
    """
    Launch the GUI application.
    
    Returns
    -------
    int
        Application exit code
    """
    # Initialize settings
    settings.ensure_directories()
    
    # Initialize logging
    logger = _initialize_logging()
    logger.info("Starting %s v%s (GUI)", settings.APP_NAME, settings.APP_VERSION)
    
    # Check dependencies
    if not _check_dependencies():
        return 1
    
    # Create Qt application
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(settings.APP_NAME)
    app.setApplicationVersion(settings.APP_VERSION)
    app.setOrganizationName(settings.ORGANIZATION)
    
    # High DPI settings
    app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    
    try:
        # Import and create main window
        from .main_window import MainWindow
        window = MainWindow()
        window.show()
        
        logger.info("GUI initialized successfully")
        
        # Start event loop
        exit_code = app.exec()
        
        logger.info("Application exited with code %d", exit_code)
        return exit_code
    
    except Exception as e:
        logger.critical("Fatal error during GUI initialization: %s", e, exc_info=True)
        
        # Show error dialog if possible
        try:
            QMessageBox.critical(
                None,
                "Application Error",
                f"Failed to start the application:\n\n{e}\n\n"
                f"Check the log file for details."
            )
        except Exception:
            print(f"FATAL ERROR: {e}")
        
        return 1


def main() -> int:
    """Main entry point."""
    return run_gui()


if __name__ == "__main__":
    sys.exit(main())
