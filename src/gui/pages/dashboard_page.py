"""
dashboard_page.py
=================
Dashboard overview page with system metrics and status.

Phase 11 revision
-----------------
- Live performance monitoring (FPS, processing duration, CPU, memory)
  polled from the shared performance monitor on a QTimer.
- Background system health check on page show, with per-component
  status indicators.
"""

import logging
from typing import Any, Dict, Optional

from PySide6.QtCore import Qt, QThread, QTimer, QObject, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout, QScrollArea,
    QGroupBox, QTreeWidget, QTreeWidgetItem, QHeaderView
)

from ..widgets.metric_card import MetricCard
from ..widgets.status_indicator import StatusIndicator, IndicatorStatus
from ..styles.colors import COLORS
from ..styles.theme import SPACING, TYPOGRAPHY
from ..utils.ui_helpers import UIHelpers

from config.settings import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Background health-check worker
# ---------------------------------------------------------------------------

class HealthCheckWorker(QObject):
    """Run the system health check off the GUI thread."""

    finished = Signal(object)   # SystemHealthReport
    error = Signal(str)

    def __init__(self, controller):
        super().__init__()
        self._controller = controller

    def run(self) -> None:
        try:
            report = self._controller.run_health_check(
                database_manager=self._controller.get_database_manager()
            )
            self.finished.emit(report)
        except Exception as e:
            logger.error("Health check failed: %s", e)
            self.error.emit(str(e))


class DashboardPage(QWidget):
    """
    Dashboard overview page displaying:
    - System metrics (camera, FPS, detections, calibration)
    - Live performance (CPU, memory, processing duration)
    - System health (dependencies, database, model, GPU)
    """

    def __init__(self, app_controller, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._controller = app_controller

        self._monitor_timer: Optional[QTimer] = None
        self._health_worker: Optional[HealthCheckWorker] = None
        self._health_thread: Optional[QThread] = None

        self._setup_ui()
        self._connect_signals()
        # Monitoring and health check start lazily on first show so that
        # transient windows (e.g. in tests) never spawn background threads.
        self._monitoring_started = False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._monitoring_started:
            self._monitoring_started = True
            self._start_monitoring()
            self._run_health_check()

    def _setup_ui(self) -> None:
        """Setup UI components."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(SPACING.PAGE_SPACING)
        layout.setContentsMargins(
            SPACING.PAGE_SPACING,
            SPACING.PAGE_SPACING,
            SPACING.PAGE_SPACING,
            SPACING.PAGE_SPACING
        )

        # Page title
        layout.addWidget(UIHelpers.create_label("Dashboard", "title"))
        layout.addWidget(UIHelpers.create_label(
            "Real-Time Object Detection and Measurement", "secondary"
        ))

        layout.addSpacing(16)

        # Metric cards grid
        metrics_grid = self._create_metrics_grid()
        layout.addLayout(metrics_grid)

        layout.addSpacing(16)

        # Live performance panel (Phase 11)
        layout.addWidget(self._create_performance_panel())

        layout.addSpacing(16)

        # System health panel (Phase 11)
        layout.addWidget(self._create_health_panel())

        layout.addStretch()

        scroll.setWidget(content)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(scroll)

    def _create_metrics_grid(self) -> QGridLayout:
        """Create metrics card grid."""
        grid = QGridLayout()
        grid.setSpacing(SPACING.SECTION_SPACING)

        self._camera_metric = MetricCard("Camera Status", "Disconnected", icon="📹")
        grid.addWidget(self._camera_metric, 0, 0)

        self._objects_metric = MetricCard("Objects Detected", "0", icon="🎯")
        grid.addWidget(self._objects_metric, 0, 1)

        self._measured_metric = MetricCard("Objects Measured", "0", icon="📏")
        grid.addWidget(self._measured_metric, 0, 2)

        self._method_metric = MetricCard("Detection Method", "Contour", icon="⚙")
        grid.addWidget(self._method_metric, 1, 0)

        self._calibration_metric = MetricCard("Calibration", "Not Active", icon="📐")
        grid.addWidget(self._calibration_metric, 1, 1)

        self._fps_metric = MetricCard("Processing FPS", "0.0", unit="FPS", icon="⚡")
        grid.addWidget(self._fps_metric, 1, 2)

        # Phase 11 — live resource cards
        self._cpu_metric = MetricCard("CPU Usage", "—", unit="%", icon="🧠")
        grid.addWidget(self._cpu_metric, 2, 0)

        self._mem_metric = MetricCard("Memory (RSS)", "—", unit="MB", icon="💾")
        grid.addWidget(self._mem_metric, 2, 1)

        self._proc_metric = MetricCard("Pipeline Duration", "—", unit="ms", icon="⏱")
        grid.addWidget(self._proc_metric, 2, 2)

        return grid

    def _create_performance_panel(self) -> QWidget:
        """Live performance monitoring panel (Phase 11)."""
        panel = UIHelpers.create_card_widget()
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(14, 12, 14, 12)

        left = QVBoxLayout()
        header = UIHelpers.create_label("Live Performance", "heading")
        left.addWidget(header)

        self._perf_details = UIHelpers.create_label(
            "Monitoring active — collecting metrics…", "secondary"
        )
        self._perf_details.setWordWrap(True)
        left.addWidget(self._perf_details)
        left.addStretch()

        right = QVBoxLayout()
        self._gpu_status = StatusIndicator("GPU: Not detected", IndicatorStatus.INACTIVE)
        right.addWidget(self._gpu_status)

        self._db_status = StatusIndicator("Database: Not checked", IndicatorStatus.INACTIVE)
        right.addWidget(self._db_status)

        self._model_status = StatusIndicator("Model: Not checked", IndicatorStatus.INACTIVE)
        right.addWidget(self._model_status)
        right.addStretch()

        layout.addLayout(left, 2)
        layout.addLayout(right, 1)
        return panel

    def _create_health_panel(self) -> QWidget:
        """System health panel with component tree (Phase 11)."""
        panel = UIHelpers.create_card_widget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(SPACING.PADDING_MEDIUM)

        header_row = QHBoxLayout()
        header_row.addWidget(UIHelpers.create_label("System Health", "heading"))
        self._overall_health = StatusIndicator(
            "Overall: checking…", IndicatorStatus.INACTIVE
        )
        header_row.addWidget(self._overall_health)
        header_row.addStretch()
        layout.addLayout(header_row)

        self._health_tree = QTreeWidget()
        self._health_tree.setHeaderLabels(["Component", "Status", "Details"])
        self._health_tree.setRootIsDecorated(False)
        self._health_tree.setAlternatingRowColors(True)
        header = self._health_tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        self._health_tree.setMaximumHeight(260)
        self._health_tree.setStyleSheet("")   # will be applied by refresh_colors
        layout.addWidget(self._health_tree)
        return panel

    def _connect_signals(self) -> None:
        """Connect controller signals."""
        self._controller.state_updated.connect(self._on_state_updated)
        self._controller.camera_status_changed.connect(self._on_camera_status_changed)
        self._controller.calibration_changed.connect(self._on_calibration_changed)

    # ------------------------------------------------------------------ #
    # Live monitoring                                                     #
    # ------------------------------------------------------------------ #

    def _start_monitoring(self) -> None:
        """Start the periodic performance polling timer."""
        interval = max(250, settings.MONITORING_INTERVAL_MS)
        self._monitor_timer = QTimer(self)
        self._monitor_timer.timeout.connect(self._on_monitor_tick)
        self._monitor_timer.start(interval)

    def _on_monitor_tick(self) -> None:
        """Pull a fresh performance snapshot and update the cards."""
        try:
            snapshot = self._controller.get_performance_snapshot()
        except Exception as e:
            logger.debug("Snapshot failed: %s", e)
            return

        if not snapshot.get("monitoring_enabled", False):
            self._cpu_metric.set_value("off")
            self._mem_metric.set_value("off")
            self._proc_metric.set_value("off")
            return

        fps = snapshot.get("fps", {})
        self._fps_metric.set_value(f"{fps.get('average_fps', 0.0):.1f}")

        resources = snapshot.get("resources", {})
        cpu = resources.get("cpu", {})
        mem = resources.get("memory", {})
        gpu = resources.get("gpu", {})

        self._cpu_metric.set_value(f"{cpu.get('overall_percent', 0.0):.0f}")
        self._mem_metric.set_value(f"{mem.get('process_rss_mb', 0.0):.0f}")

        pipeline = snapshot.get("last_pipeline")
        if pipeline is not None:
            self._proc_metric.set_value(f"{pipeline.get('total_duration_ms', 0.0):.0f}")
        else:
            self._proc_metric.set_value("—")

        if gpu.get("available"):
            self._gpu_status.set_status(
                IndicatorStatus.SUCCESS,
                f"GPU: {gpu.get('device_name', 'GPU')} "
                f"({gpu.get('memory_used_mb', 0):.0f}/{gpu.get('memory_total_mb', 0):.0f} MB)"
            )
        else:
            self._gpu_status.set_status(
                IndicatorStatus.INACTIVE, "GPU: Not available (CPU processing)"
            )

        self._perf_details.setText(
            f"CPU {cpu.get('overall_percent', 0.0):.0f}%  ·  "
            f"RAM {mem.get('process_rss_mb', 0.0):.0f} MB  ·  "
            f"Inst. FPS {fps.get('current_fps', 0.0):.1f}  ·  "
            f"Avg FPS {fps.get('average_fps', 0.0):.1f}"
        )

    # ------------------------------------------------------------------ #
    # Health check                                                        #
    # ------------------------------------------------------------------ #

    def _run_health_check(self) -> None:
        """Run the health check once in a background thread."""
        self._overall_health.set_status(IndicatorStatus.INACTIVE, "Overall: checking…")

        self._health_worker = HealthCheckWorker(self._controller)
        self._health_thread = QThread(self)
        self._health_worker.moveToThread(self._health_thread)
        self._health_thread.started.connect(self._health_worker.run)
        self._health_worker.finished.connect(self._on_health_ready)
        self._health_worker.error.connect(self._on_health_error)
        self._health_worker.finished.connect(self._health_thread.quit)
        self._health_worker.finished.connect(self._health_worker.deleteLater)
        self._health_thread.finished.connect(self._health_thread.deleteLater)
        self._health_thread.start()

    def _on_health_ready(self, report) -> None:
        """Populate the health tree from a SystemHealthReport."""
        self._health_tree.clear()

        status_colors = {
            "healthy": (IndicatorStatus.SUCCESS, "●"),
            "warning": (IndicatorStatus.WARNING, "▲"),
            "unavailable": (IndicatorStatus.INACTIVE, "○"),
            "error": (IndicatorStatus.ERROR, "✖"),
        }

        for item in report.items:
            ind, glyph = status_colors.get(item.status.value, (IndicatorStatus.INACTIVE, "?"))
            tree_item = QTreeWidgetItem([
                item.name.replace("::", " · ").replace("_", " ").title(),
                f"{glyph} {item.status.value}",
                item.message,
            ])
            from src.gui.styles.theme_helper import current_colors
            C = current_colors()
            color = {
                "healthy":     C.SUCCESS,
                "warning":     C.WARNING,
                "unavailable": C.TEXT_SECONDARY,
                "error":       C.ERROR,
            }.get(item.status.value, C.TEXT_PRIMARY)
            tree_item.setForeground(1, QColor(color))
            self._health_tree.addTopLevelItem(tree_item)

            # Feed specific status indicators
            if item.name == "database":
                self._db_status.set_status(
                    {"healthy": IndicatorStatus.SUCCESS,
                     "warning": IndicatorStatus.WARNING,
                     "error": IndicatorStatus.ERROR}.get(
                        item.status.value, IndicatorStatus.INACTIVE),
                    f"Database: {item.status.value}"
                )
            if item.name == "yolo_model":
                self._model_status.set_status(
                    {"healthy": IndicatorStatus.SUCCESS,
                     "warning": IndicatorStatus.WARNING,
                     "error": IndicatorStatus.ERROR}.get(
                        item.status.value, IndicatorStatus.INACTIVE),
                    f"Model: {item.status.value}"
                )

        overall = report.overall_status.value
        self._overall_health.set_status(
            {
                "healthy": IndicatorStatus.SUCCESS,
                "warning": IndicatorStatus.WARNING,
                "error": IndicatorStatus.ERROR,
                "unavailable": IndicatorStatus.INACTIVE,
            }.get(overall, IndicatorStatus.INACTIVE),
            f"Overall: {overall}"
        )

    def _on_health_error(self, msg: str) -> None:
        self._overall_health.set_status(
            IndicatorStatus.ERROR, "Health check failed"
        )
        logger.error("Health check error: %s", msg)

    # ------------------------------------------------------------------ #
    # State updates                                                       #
    # ------------------------------------------------------------------ #

    def _on_state_updated(self, state: Dict[str, Any]) -> None:
        """Handle state updates."""
        self._objects_metric.set_value(state.get("total_objects_detected", 0))
        self._measured_metric.set_value(state.get("total_objects_measured", 0))
        self._method_metric.set_value(
            state.get("detection_method", "contour").capitalize()
        )
        self._fps_metric.set_value(f"{state.get('fps', 0.0):.1f}")

    def _on_camera_status_changed(self, connected: bool) -> None:
        """Handle camera status changes."""
        if connected:
            self._camera_metric.set_success("Connected")
        else:
            self._camera_metric.set_error("Disconnected")

    def _on_calibration_changed(self, profile) -> None:
        """Handle calibration changes."""
        if profile:
            self._calibration_metric.set_success("Active")
        else:
            self._calibration_metric.set_value("Not Active")

    def refresh_colors(self, _mode: str = "") -> None:
        """Re-apply inline stylesheets after theme switch."""
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        if hasattr(self, "_health_tree"):
            self._health_tree.setStyleSheet(f"""
                QTreeWidget {{
                    background: {C.BACKGROUND_LIGHT};
                    color: {C.TEXT_PRIMARY};
                    border: none;
                    font-size: 9pt;
                }}
                QTreeWidget::item {{ padding: 3px 4px; }}
                QTreeWidget::item:hover {{ background: {C.BACKGROUND_HOVER}; }}
            """)

    def cleanup(self) -> None:
        """Stop timers and threads when leaving the page."""
        if self._monitor_timer is not None:
            self._monitor_timer.stop()
        if self._health_thread is not None and self._health_thread.isRunning():
            self._health_thread.quit()
            self._health_thread.wait(2000)
