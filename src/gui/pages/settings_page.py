"""
settings_page.py
================
Application settings and system information page.

Phase 11 revision
-----------------
- Adds Phase 11 monitoring configuration section (enable/disable,
  interval display, frame queue size).
- Adds system capability report (psutil, CUDA, cores).
- Shows current monitoring stats pulled from the controller.
"""

import os
import sys
import platform

try:
    import cv2
    _CV2_VERSION = cv2.__version__
except ImportError:
    _CV2_VERSION = "unavailable"

from PySide6 import QtCore
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox,
    QSpinBox, QComboBox, QCheckBox, QPushButton,
    QScrollArea, QFrame
)

from ..utils.ui_helpers import UIHelpers
from ..styles.theme import SPACING
from ..styles.colors import COLORS
from config.settings import settings


class SettingsPage(QWidget):
    """Application settings and system information page."""

    def __init__(self, app_controller, parent=None):
        super().__init__(parent)
        self._controller = app_controller
        self._stats_timer: QTimer | None = None
        self._setup_ui()
        self._start_stats_refresh()

    def _setup_ui(self) -> None:
        """Setup UI."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(SPACING.PAGE_SPACING)
        layout.setContentsMargins(
            SPACING.PAGE_SPACING, SPACING.PAGE_SPACING,
            SPACING.PAGE_SPACING, SPACING.PAGE_SPACING
        )

        layout.addWidget(UIHelpers.create_label("Settings", "title"))

        # --- General settings ---
        general_group = QGroupBox("General Settings")
        general_layout = QVBoxLayout(general_group)

        general_layout.addWidget(UIHelpers.create_label("Default Camera Index:", "secondary"))
        self._cam_spin = QSpinBox()
        self._cam_spin.setRange(0, 10)
        self._cam_spin.setValue(settings.CAMERA_INDEX)
        general_layout.addWidget(self._cam_spin)

        general_layout.addWidget(UIHelpers.create_label("Measurement Unit:", "secondary"))
        unit_combo = QComboBox()
        unit_combo.addItems(["cm", "mm", "m", "in"])
        unit_combo.setCurrentText(settings.DEFAULT_MEASUREMENT_UNIT)
        general_layout.addWidget(unit_combo)

        general_layout.addWidget(UIHelpers.create_label("Detection Method:", "secondary"))
        method_combo = QComboBox()
        method_combo.addItems(["Contour Detection", "YOLO Detection"])
        general_layout.addWidget(method_combo)

        layout.addWidget(general_group)

        # --- Phase 11: Performance monitoring ---
        mon_group = QGroupBox("Performance Monitoring  (Phase 11)")
        mon_layout = QVBoxLayout(mon_group)

        self._monitoring_check = QCheckBox("Enable detailed performance monitoring")
        self._monitoring_check.setChecked(settings.MONITORING_ENABLED)
        self._monitoring_check.toggled.connect(self._on_monitoring_toggled)
        mon_layout.addWidget(self._monitoring_check)

        interval_row = QHBoxLayout()
        interval_row.addWidget(UIHelpers.create_label("Sampling interval:", "secondary"))
        interval_row.addWidget(UIHelpers.create_label(
            f"{settings.MONITORING_INTERVAL_MS} ms (config)", "mono"
        ))
        interval_row.addStretch()
        mon_layout.addLayout(interval_row)

        queue_row = QHBoxLayout()
        queue_row.addWidget(UIHelpers.create_label("Frame queue size:", "secondary"))
        queue_row.addWidget(UIHelpers.create_label(
            str(settings.FRAME_QUEUE_SIZE), "mono"
        ))
        queue_row.addStretch()
        mon_layout.addLayout(queue_row)

        self._stats_label = UIHelpers.create_label("Stats: —", "secondary")
        self._stats_label.setWordWrap(True)
        mon_layout.addWidget(self._stats_label)

        refresh_btn = UIHelpers.create_button("⟳  Refresh Stats", "secondary")
        refresh_btn.setFixedWidth(150)
        refresh_btn.clicked.connect(self._refresh_stats)
        mon_layout.addWidget(refresh_btn)

        layout.addWidget(mon_group)

        # --- System information ---
        sys_group = QGroupBox("System Information")
        sys_layout = QVBoxLayout(sys_group)

        cores = os.cpu_count() or 1
        try:
            import psutil
            mem_total = psutil.virtual_memory().total / (1024 ** 3)
            mem_str = f"{mem_total:.1f} GB"
            proc = platform.processor() or platform.machine()
        except ImportError:
            mem_str = "psutil not installed"
            proc = platform.machine()

        try:
            import torch
            cuda_ok = torch.cuda.is_available()
            cuda_str = torch.cuda.get_device_name(0) if cuda_ok else "No CUDA GPU"
        except ImportError:
            cuda_str = "torch not installed"

        pyside_ver = getattr(QtCore, "__version__", "unknown")

        info_items = [
            ("Application", f"{settings.APP_NAME} v{settings.APP_VERSION}"),
            ("Python", f"{sys.version.split()[0]}  ({platform.architecture()[0]})"),
            ("PySide6", f"{pyside_ver} (Qt {QtCore.qVersion()})"),
            ("OpenCV", _CV2_VERSION),
            ("Platform", f"{platform.system()} {platform.release()}"),
            ("CPU Cores", f"{cores} logical"),
            ("RAM", mem_str),
            ("GPU / CUDA", cuda_str),
        ]

        for label, value in info_items:
            row = QHBoxLayout()
            row.addWidget(UIHelpers.create_label(f"{label}:", "secondary"))
            row.addWidget(UIHelpers.create_label(value, "mono"))
            row.addStretch()
            sys_layout.addLayout(row)

        layout.addWidget(sys_group)
        layout.addStretch()

        scroll.setWidget(content)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(scroll)

    def _on_monitoring_toggled(self, enabled: bool) -> None:
        """Persist the monitoring toggle through the controller."""
        try:
            self._controller.set_monitoring_enabled(enabled)
        except Exception:
            pass

    def _start_stats_refresh(self) -> None:
        """Refresh monitoring stats every 2 seconds when visible."""
        self._stats_timer = QTimer(self)
        self._stats_timer.timeout.connect(self._refresh_stats)
        self._stats_timer.start(2000)

    def _refresh_stats(self) -> None:
        """Pull latest monitoring stats and update the label."""
        try:
            stats = self._controller.get_monitoring_stats()
            pipeline = stats.get("pipeline", {})
            avg_ms = pipeline.get("avg_ms", 0.0)
            avg_fps = pipeline.get("avg_fps", 0.0)
            count = pipeline.get("count", 0)
            cpu = stats.get("cpu_percent", 0.0)
            mem = stats.get("memory_rss_mb", 0.0)
            self._stats_label.setText(
                f"Frames processed: {count}  ·  "
                f"Avg pipeline: {avg_ms:.1f} ms  ·  "
                f"Avg FPS: {avg_fps:.1f}  ·  "
                f"CPU: {cpu:.0f}%  ·  "
                f"RAM: {mem:.0f} MB"
            )
        except Exception as e:
            self._stats_label.setText(f"Stats unavailable: {e}")

    def cleanup(self) -> None:
        """Stop the stats timer when navigating away."""
        if self._stats_timer:
            self._stats_timer.stop()
