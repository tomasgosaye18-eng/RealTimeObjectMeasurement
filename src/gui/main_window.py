"""
main_window.py
==============
Main application window with sidebar navigation and page management.
"""

import logging
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QStackedWidget,
    QStatusBar
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
from typing import Optional

from .app_controller import AppController
from .widgets.sidebar import SidebarWidget
from .widgets.topbar import TopBarWidget
from .widgets.status_indicator import IndicatorStatus
from .pages import (
    DashboardPage, LiveDetectionPage, ImageProcessingPage,
    ObjectDetectionPage, MeasurementPage, CalibrationPage,
    ComparisonPage, SettingsPage,
    # Phase 10
    HistoryPage, AnalyticsPage, ReportsPage,
)
from .styles.colors import COLORS
from .styles.theme import DIMENSIONS

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """
    Main application window.
    
    Layout:
    - Sidebar (left): Navigation
    - Topbar: Page title and status
    - Content (center): Active page
    - Statusbar (bottom): Application status
    """
    
    def __init__(self):
        super().__init__()
        
        # App controller (business logic)
        self._controller = AppController(self)
        
        # Pages dictionary
        self._pages = {}
        self._current_page: Optional[QWidget] = None
        
        # Setup
        self._setup_window()
        self._setup_ui()
        self._connect_signals()
        self._navigate_to("dashboard")
        
        logger.info("Main window initialized")
    
    def _setup_window(self) -> None:
        """Configure main window properties."""
        self.setWindowTitle("Real-Time Object Detection and Measurement")
        self.setMinimumSize(1200, 700)
        self.resize(1400, 850)

        # Import theme manager and apply default (dark) stylesheet
        from .styles.theme_manager import theme_manager
        self._theme_manager = theme_manager
        self.setStyleSheet(self._theme_manager.get_stylesheet())
    
    def _setup_ui(self) -> None:
        """Setup main UI structure."""
        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        
        layout = QVBoxLayout(central)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # --- Top bar ---
        self._topbar = TopBarWidget()
        layout.addWidget(self._topbar)
        
        # --- Main content area ---
        content_layout = QHBoxLayout()
        content_layout.setSpacing(0)
        content_layout.setContentsMargins(0, 0, 0, 0)
        
        # Sidebar
        self._sidebar = SidebarWidget()
        content_layout.addWidget(self._sidebar)
        
        # Page stack
        self._page_stack = QStackedWidget()
        content_layout.addWidget(self._page_stack)
        
        layout.addLayout(content_layout)
        
        # --- Status bar ---
        self._setup_statusbar()
        
        # --- Create pages ---
        self._create_pages()
    
    def _setup_statusbar(self) -> None:
        """Setup bottom status bar."""
        statusbar = QStatusBar()
        statusbar.setObjectName("mainStatusBar")
        statusbar.setStyleSheet(f"""
            QStatusBar#mainStatusBar {{
                background: {COLORS.BACKGROUND_MEDIUM};
                border-top: 1px solid {COLORS.BORDER_SUBTLE};
                color: {COLORS.TEXT_SECONDARY};
                min-height: {DIMENSIONS.STATUSBAR_HEIGHT}px;
            }}
        """)
        
        self.setStatusBar(statusbar)
        statusbar.showMessage("Ready")
    
    def _create_pages(self) -> None:
        """Instantiate and register all application pages."""
        pages_config = [
            ("dashboard",        "📊 Dashboard",          DashboardPage),
            ("live_detection",   "📹 Live Detection",     LiveDetectionPage),
            ("image_processing", "🖼 Image Processing",   ImageProcessingPage),
            ("object_detection", "🎯 Object Detection",   ObjectDetectionPage),
            ("measurement",      "📏 Measurement",        MeasurementPage),
            ("calibration",      "⚙ Calibration",         CalibrationPage),
            # Phase 10 — data management
            ("history",          "🕑 History",             HistoryPage),
            ("analytics",        "📈 Analytics",           AnalyticsPage),
            ("reports",          "📄 Reports",             ReportsPage),
            # ---
            ("settings",         "⚙ Settings",            SettingsPage),
        ]
        
        for page_id, page_title, PageClass in pages_config:
            try:
                page = PageClass(self._controller, self)
                self._pages[page_id] = {
                    "widget": page,
                    "title": page_title
                }
                self._page_stack.addWidget(page)
                logger.debug("Created page: %s", page_id)
            
            except Exception as e:
                logger.error("Failed to create page %s: %s", page_id, e)
    
    def _connect_signals(self) -> None:
        """Connect signals and slots."""
        # Sidebar navigation
        self._sidebar.page_changed.connect(self._navigate_to)
        
        # Theme toggle from topbar
        self._topbar.theme_toggle_requested.connect(self._on_theme_toggle)
        
        # Controller signals
        self._controller.error_occurred.connect(self._on_error)
        self._controller.camera_status_changed.connect(self._on_camera_status_changed)
        self._controller.calibration_changed.connect(self._on_calibration_changed)
        self._controller.state_updated.connect(self._on_state_updated)
    
    # ------------------------------------------------------------------ #
    # Theme                                                               #
    # ------------------------------------------------------------------ #

    def _on_theme_toggle(self) -> None:
        """Switch between dark and light mode and refresh every widget."""
        from src.gui.styles.theme_helper import current_colors
        new_mode = self._theme_manager.toggle()
        C = current_colors()

        # 1. Apply global QSS
        self.setStyleSheet(self._theme_manager.get_stylesheet())

        # 2. Explicitly set background on the structural Qt widgets that
        #    don't always pick up QSS changes (QMainWindow, QStackedWidget,
        #    QScrollArea content, central widget)
        bg    = C.BACKGROUND_DARK
        bg_md = C.BACKGROUND_MEDIUM
        bdr   = C.BORDER_SUBTLE
        txt   = C.TEXT_PRIMARY
        txt2  = C.TEXT_SECONDARY

        self.centralWidget().setStyleSheet(f"background: {bg};")
        self._page_stack.setStyleSheet(f"QStackedWidget {{ background: {bg}; }}")

        # Update status bar
        self.statusBar().setStyleSheet(f"""
            QStatusBar {{
                background: {bg_md};
                border-top: 1px solid {bdr};
                color: {txt2};
                min-height: 32px;
            }}
        """)

        # Repaint every page's scroll-area content
        for page_info in self._pages.values():
            w = page_info["widget"]
            # Set background on the page widget itself, explicitly preserve
            # button text colours so the QWidget rule doesn't swallow them.
            w.setStyleSheet(
                f"QWidget {{ background: {bg}; }}"
                f"QLabel {{ background: transparent; }}"
                f"QFrame {{ background: transparent; }}"
                f"QPushButton {{ background: transparent; color: {txt}; }}"
                f"QPushButton[class='primary'] {{ background: {C.ACCENT_PRIMARY}; color: {C.TEXT_INVERTED}; border-color: {C.ACCENT_PRIMARY}; }}"
                f"QPushButton[class='success'] {{ background: {C.SUCCESS}; color: white; border-color: {C.SUCCESS}; }}"
                f"QPushButton[class='danger']  {{ background: {C.ERROR};   color: white; border-color: {C.ERROR};   }}"
                f"QPushButton[class='warning'] {{ background: {C.WARNING}; color: {C.TEXT_INVERTED}; border-color: {C.WARNING}; }}"
                f"QPushButton[class='secondary'] {{ background: {C.BACKGROUND_LIGHT}; color: {txt}; }}"
                # QCheckBox: reset background so the global QSS indicator
                # rules are not overridden by the broad QWidget rule above.
                f"QCheckBox {{ background: transparent; color: {txt}; spacing: 8px; }}"
                f"QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {C.BORDER_MEDIUM}; border-radius: 3px; background: {C.BACKGROUND_MEDIUM}; }}"
                f"QCheckBox::indicator:checked {{ background: {C.ACCENT_PRIMARY}; border-color: {C.ACCENT_PRIMARY}; }}"
                f"QCheckBox::indicator:hover {{ border-color: {C.ACCENT_PRIMARY}; }}"
                f"QCheckBox::indicator:disabled {{ background: {C.BACKGROUND_LIGHT}; border-color: {C.BORDER_SUBTLE}; }}"
                # QGroupBox: keep its border visible after the QWidget override.
                f"QGroupBox {{ background: transparent; border: 1px solid {C.BORDER_SUBTLE}; border-radius: 6px; margin-top: 6px; padding-top: 6px; }}"
                f"QGroupBox::title {{ subcontrol-origin: margin; left: 8px; color: {C.TEXT_SECONDARY}; background: transparent; }}"
            )
            from PySide6.QtWidgets import QScrollArea
            for sa in w.findChildren(QScrollArea):
                sa.setStyleSheet(
                    f"QScrollArea {{ background: {bg}; border: none; }}"
                )
                if sa.widget():
                        sa.widget().setStyleSheet(
                            f"QWidget {{ background: {bg}; }}"
                            f"QLabel {{ background: transparent; }}"
                            f"QPushButton {{ background: transparent; color: {txt}; }}"
                            f"QPushButton[class='primary'] {{ background: {C.ACCENT_PRIMARY}; color: {C.TEXT_INVERTED}; border-color: {C.ACCENT_PRIMARY}; }}"
                            f"QPushButton[class='success'] {{ background: {C.SUCCESS}; color: white; border-color: {C.SUCCESS}; }}"
                            f"QPushButton[class='danger']  {{ background: {C.ERROR};   color: white; border-color: {C.ERROR};   }}"
                            f"QPushButton[class='secondary'] {{ background: {C.BACKGROUND_LIGHT}; color: {txt}; }}"
                            f"QCheckBox {{ background: transparent; color: {txt}; spacing: 8px; }}"
                            f"QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {C.BORDER_MEDIUM}; border-radius: 3px; background: {C.BACKGROUND_MEDIUM}; }}"
                            f"QCheckBox::indicator:checked {{ background: {C.ACCENT_PRIMARY}; border-color: {C.ACCENT_PRIMARY}; }}"
                            f"QCheckBox::indicator:hover {{ border-color: {C.ACCENT_PRIMARY}; }}"
                            f"QCheckBox::indicator:disabled {{ background: {C.BACKGROUND_LIGHT}; border-color: {C.BORDER_SUBTLE}; }}"
                            f"QGroupBox {{ background: transparent; border: 1px solid {C.BORDER_SUBTLE}; border-radius: 6px; margin-top: 6px; padding-top: 6px; }}"
                            f"QGroupBox::title {{ subcontrol-origin: margin; left: 8px; color: {C.TEXT_SECONDARY}; background: transparent; }}"
                        )

        # 3. Force Qt to flush style caches on every child widget
        self._force_repaint(self)
        self.update()
        self.repaint()

        # 4. Refresh widgets with local stylesheets
        self._topbar.refresh_colors(new_mode)
        self._sidebar.refresh_colors(new_mode)
        self._refresh_tree(self, new_mode)

        logger.info("Theme switched to: %s", new_mode)

    def _force_repaint(self, root) -> None:
        """Force Qt to re-apply the global stylesheet on every child widget."""
        from PySide6.QtWidgets import QApplication, QWidget as _W, QFrame
        style = QApplication.style()
        for child in root.findChildren(_W):
            try:
                style.unpolish(child)
                style.polish(child)
                child.update()
            except Exception:
                pass

    def _refresh_tree(self, root, mode: str) -> None:
        """Recursively refresh all widgets that expose refresh_colors()."""
        for child in root.findChildren(object):
            if child is root:
                continue
            if hasattr(child, "refresh_colors") and callable(child.refresh_colors):
                try:
                    child.refresh_colors(mode)
                except Exception as e:
                    logger.debug(
                        "refresh_colors failed on %s: %s",
                        type(child).__name__, e
                    )

    # ------------------------------------------------------------------ #
    # Navigation                                                          #
    # ------------------------------------------------------------------ #
    
    def _navigate_to(self, page_id: str) -> None:
        """
        Navigate to a specific page.
        
        Parameters
        ----------
        page_id : str
            Page identifier
        """
        if page_id not in self._pages:
            logger.warning("Page not found: %s", page_id)
            return
        
        page_info = self._pages[page_id]
        page_widget = page_info["widget"]
        page_title = page_info["title"]
        
        # Cleanup previous page
        if self._current_page and hasattr(self._current_page, "cleanup"):
            try:
                self._current_page.cleanup()
            except Exception as e:
                logger.error("Page cleanup error: %s", e)
        
        # Switch page
        self._page_stack.setCurrentWidget(page_widget)
        self._current_page = page_widget
        
        # Update UI
        self._topbar.set_page_title(page_title)
        self._sidebar.set_active_page(page_id)
        
        logger.debug("Navigated to: %s", page_id)
    
    # ------------------------------------------------------------------ #
    # Event handlers                                                      #
    # ------------------------------------------------------------------ #
    
    def _on_error(self, message: str) -> None:
        """Handle application errors."""
        self.statusBar().showMessage(f"Error: {message}", 5000)
        logger.error("Application error: %s", message)
    
    def _on_camera_status_changed(self, connected: bool) -> None:
        """Handle camera status changes."""
        self._topbar.set_camera_status(connected)
        
        if connected:
            self.statusBar().showMessage("Camera connected", 2000)
        else:
            self.statusBar().showMessage("Camera disconnected", 2000)
    
    def _on_calibration_changed(self, profile) -> None:
        """Handle calibration profile changes."""
        if profile:
            self.statusBar().showMessage(f"Calibration active: {profile.name}", 3000)
        else:
            self.statusBar().showMessage("Calibration cleared", 2000)
    
    def _on_state_updated(self, state: dict) -> None:
        """Handle application state updates."""
        if state.get("camera_connected"):
            fps = state.get("fps", 0.0)
            if fps > 0:
                self._topbar.set_processing_status(
                    IndicatorStatus.SUCCESS,
                    f"Processing: {fps:.1f} FPS"
                )
            else:
                self._topbar.set_processing_status(
                    IndicatorStatus.WARNING,
                    "Processing..."
                )
        else:
            self._topbar.set_processing_status(
                IndicatorStatus.SUCCESS,
                "Ready"
            )
        
        # Update status bar with detection method
        method = state.get("detection_method", "contour").capitalize()
        connected = state.get("camera_connected", False)
        if connected:
            fps = state.get("fps", 0.0)
            self.statusBar().showMessage(
                f"{method} detection  ·  FPS: {fps:.1f}", 0
            )
    
    # ------------------------------------------------------------------ #
    # Window lifecycle                                                    #
    # ------------------------------------------------------------------ #
    
    def closeEvent(self, event: QCloseEvent) -> None:
        """Handle application close."""
        logger.info("Application closing...")
        
        # Cleanup current page
        if self._current_page and hasattr(self._current_page, "cleanup"):
            try:
                self._current_page.cleanup()
            except Exception as e:
                logger.error("Page cleanup error on close: %s", e)
        
        # Shutdown controller
        try:
            self._controller.shutdown()
        except Exception as e:
            logger.error("Controller shutdown error: %s", e)
        
        logger.info("Application closed")
        event.accept()
