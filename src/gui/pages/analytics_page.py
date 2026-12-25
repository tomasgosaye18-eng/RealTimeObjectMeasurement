"""
analytics_page.py
=================
Analytics page — Phase 10 GUI integration.

Displays real statistical summaries computed from stored measurement
sessions: total counts, success rates, dimension statistics, method
distribution, recent activity, and class distribution.
All values come from actual database records — no fabricated data.
"""

import logging
from datetime import datetime
from typing import Any, Dict, Optional

from PySide6.QtCore import Qt, QThread, Signal, QObject
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QFrame, QScrollArea, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QComboBox,
)

from ..styles.colors import COLORS
from ..styles.theme import SPACING
from ..utils.ui_helpers import UIHelpers

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

class AnalyticsWorker(QObject):
    """Compute analytics summary in a background thread."""

    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, db_manager, preferred_unit: str = ""):
        super().__init__()
        self._db = db_manager
        self._unit = preferred_unit or None

    def run(self) -> None:
        try:
            from src.analytics import AnalyticsEngine
            engine = AnalyticsEngine(self._db)
            summary = engine.get_full_summary(preferred_unit=self._unit)
            self.finished.emit(summary.as_dict())
        except Exception as e:
            logger.error("Analytics compute failed: %s", e)
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Small stat card widget
# ---------------------------------------------------------------------------

class _StatCard(QFrame):
    """A single metric card: icon + value + label."""

    def __init__(self, label: str, icon: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("statCard")
        self.setFrameShape(QFrame.StyledPanel)
        self._do_style()

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(4)
        layout.setContentsMargins(12, 12, 12, 12)

        self._icon_lbl = QLabel(icon)
        self._icon_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._icon_lbl)

        self._value_lbl = QLabel("—")
        self._value_lbl.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._value_lbl)

        self._label_lbl = QLabel(label)
        self._label_lbl.setAlignment(Qt.AlignCenter)
        self._label_lbl.setWordWrap(True)
        layout.addWidget(self._label_lbl)

        self._refresh_labels()
        self.setMinimumSize(140, 120)

    def _do_style(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        self.setStyleSheet(f"""
            QFrame#statCard {{
                background: {C.BACKGROUND_LIGHT};
                border: 1px solid {C.BORDER_SUBTLE};
                border-radius: 8px;
                padding: 4px;
            }}
        """)

    def _refresh_labels(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        self._icon_lbl.setStyleSheet(f"font-size: 22pt; color: {C.ACCENT_PRIMARY};")
        self._value_lbl.setStyleSheet(
            f"font-size: 20pt; font-weight: bold; color: {C.TEXT_PRIMARY};"
        )
        self._label_lbl.setStyleSheet(f"font-size: 9pt; color: {C.TEXT_SECONDARY};")

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_style()
        self._refresh_labels()

    def set_value(self, value: Any, color: str = "") -> None:
        self._value_lbl.setText(str(value))
        if color:
            self._value_lbl.setStyleSheet(
                f"font-size: 20pt; font-weight: bold; color: {color};"
            )

    def set_success(self, value: Any) -> None:
        self.set_value(value, COLORS.SUCCESS)

    def set_warning(self, value: Any) -> None:
        self.set_value(value, COLORS.WARNING)

    def set_error(self, value: Any) -> None:
        self.set_value(value, COLORS.ERROR)


# ---------------------------------------------------------------------------
# Analytics Page
# ---------------------------------------------------------------------------

class AnalyticsPage(QWidget):
    """
    Analytics page displaying statistical summaries over all stored
    measurement data.

    Sections
    --------
    - Summary cards: totals, success rate, calibration ratio
    - Dimension statistics table (grouped by unit)
    - Detection method distribution
    - Object class distribution (YOLO)
    - Recent session activity list
    """

    def __init__(self, app_controller, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._controller = app_controller
        self._db_manager = None
        self._worker: Optional[AnalyticsWorker] = None
        self._thread: Optional[QThread] = None
        self._setup_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        # Outer scroll area so the page works at any window height
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        self._content_layout = QVBoxLayout(content)
        self._content_layout.setSpacing(SPACING.PAGE_SPACING)
        self._content_layout.setContentsMargins(
            SPACING.PAGE_SPACING, SPACING.PAGE_SPACING,
            SPACING.PAGE_SPACING, SPACING.PAGE_SPACING,
        )

        # Title row
        title_row = QHBoxLayout()
        title_row.addWidget(UIHelpers.create_label("Analytics", "title"))
        title_row.addStretch()

        # Unit selector
        title_row.addWidget(UIHelpers.create_label("Unit:", "secondary"))
        self._unit_combo = QComboBox()
        self._unit_combo.addItems(["Auto", "cm", "mm", "m", "in"])
        self._unit_combo.setFixedWidth(80)
        title_row.addWidget(self._unit_combo)

        self._refresh_btn = UIHelpers.create_button("⟳  Refresh", "secondary")
        self._refresh_btn.setFixedWidth(100)
        self._refresh_btn.clicked.connect(self._load_analytics)
        title_row.addWidget(self._refresh_btn)

        self._content_layout.addLayout(title_row)

        self._content_layout.addWidget(UIHelpers.create_label(
            "Statistical summary computed from stored measurement sessions.",
            "secondary",
        ))

        # --- Summary cards ---
        self._content_layout.addWidget(
            UIHelpers.create_label("Overview", "heading")
        )
        self._cards_grid = QGridLayout()
        self._cards_grid.setSpacing(SPACING.SECTION_SPACING)
        self._content_layout.addLayout(self._cards_grid)

        self._card_sessions    = _StatCard("Total Sessions",         "🗂")
        self._card_objects     = _StatCard("Objects Detected",       "🎯")
        self._card_measured    = _StatCard("Successfully Measured",  "📏")
        self._card_failed      = _StatCard("Failed Measurements",    "⚠")
        self._card_rate        = _StatCard("Success Rate",           "✅")
        self._card_calibrated  = _StatCard("Calibrated Sessions",    "📐")

        for col, card in enumerate([
            self._card_sessions, self._card_objects, self._card_measured,
            self._card_failed,   self._card_rate,    self._card_calibrated,
        ]):
            self._cards_grid.addWidget(card, 0, col)

        # --- Dimension statistics ---
        self._content_layout.addWidget(UIHelpers.create_separator())
        self._content_layout.addWidget(
            UIHelpers.create_label("Dimension Statistics", "heading")
        )
        self._dim_note = UIHelpers.create_label(
            "Statistics computed only from successful measurements, "
            "grouped by unit to prevent mixing incompatible values.",
            "secondary",
        )
        self._dim_note.setWordWrap(True)
        self._content_layout.addWidget(self._dim_note)
        self._dim_table = self._build_dim_table()
        self._content_layout.addWidget(self._dim_table)

        # --- Method distribution ---
        self._content_layout.addWidget(UIHelpers.create_separator())
        self._content_layout.addWidget(
            UIHelpers.create_label("Detection Method Distribution", "heading")
        )
        self._method_table = self._build_method_table()
        self._content_layout.addWidget(self._method_table)

        # --- Class distribution ---
        self._content_layout.addWidget(UIHelpers.create_separator())
        self._content_layout.addWidget(
            UIHelpers.create_label("Detected Object Classes  (YOLO only)", "heading")
        )
        self._class_table = self._build_class_table()
        self._content_layout.addWidget(self._class_table)

        # --- Recent activity ---
        self._content_layout.addWidget(UIHelpers.create_separator())
        self._content_layout.addWidget(
            UIHelpers.create_label("Recent Session Activity  (last 30 days)", "heading")
        )
        self._activity_table = self._build_activity_table()
        self._content_layout.addWidget(self._activity_table)

        self._content_layout.addStretch()

        scroll.setWidget(content)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(scroll)

    # ------------------------------------------------------------------
    # Table builders (empty — populated after data loads)
    # ------------------------------------------------------------------

    def _make_table(self, headers: list, max_height: int = 220) -> QTableWidget:
        tbl = QTableWidget(0, len(headers))
        tbl.setHorizontalHeaderLabels(headers)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tbl.verticalHeader().setVisible(False)
        tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl.setAlternatingRowColors(True)
        tbl.setMaximumHeight(max_height)
        tbl.setStyleSheet("")   # applied by refresh_colors
        return tbl

    def _build_dim_table(self) -> QTableWidget:
        return self._make_table([
            "Unit", "Count", "Avg Width", "Avg Height",
            "Avg Area", "Min Area", "Max Area", "Area Unit",
        ])

    def _build_method_table(self) -> QTableWidget:
        return self._make_table(["Detection Method", "Session Count", "Percentage"], max_height=140)

    def _build_class_table(self) -> QTableWidget:
        return self._make_table(["Class Name", "Detection Count"], max_height=180)

    def _build_activity_table(self) -> QTableWidget:
        return self._make_table(["Date", "Sessions"], max_height=200)

    # ------------------------------------------------------------------
    # Page lifecycle
    # ------------------------------------------------------------------

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._ensure_db()
        self._load_analytics()

    def refresh_colors(self, _mode: str = "") -> None:
        """Re-apply inline stylesheets after theme switch."""
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        tbl_style = f"""
            QTableWidget {{
                background: {C.BACKGROUND_LIGHT};
                color: {C.TEXT_PRIMARY};
                gridline-color: {C.BORDER_SUBTLE};
                font-size: 9pt;
                border: none;
            }}
            QHeaderView::section {{
                background: {C.BACKGROUND_MEDIUM};
                color: {C.ACCENT_PRIMARY};
                padding: 5px 8px;
                border: none;
                font-weight: bold;
            }}
            QTableWidget::item:alternate {{
                background: {C.BACKGROUND_HOVER};
            }}
        """
        for attr in ("_class_table", "_dim_table", "_method_table"):
            tbl = getattr(self, attr, None)
            if tbl is not None:
                tbl.setStyleSheet(tbl_style)

    def cleanup(self) -> None:
        if self._thread and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(2000)

    def _ensure_db(self) -> None:
        """Use the shared DatabaseManager from the app controller."""
        if self._db_manager is not None:
            return
        shared = getattr(self._controller, "get_database_manager", None)
        if shared is not None:
            self._db_manager = shared()
            if self._db_manager is not None:
                return
        try:
            from src.database import DatabaseManager
            self._db_manager = DatabaseManager()
            self._db_manager.initialize()
        except Exception as e:
            logger.error("DB init failed: %s", e)
            self._db_manager = None

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_analytics(self) -> None:
        if self._db_manager is None:
            self._show_empty()
            return

        if self._thread and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1000)

        unit = self._unit_combo.currentText()
        unit = "" if unit == "Auto" else unit

        self._worker = AnalyticsWorker(self._db_manager, preferred_unit=unit)
        self._thread = QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_analytics_ready)
        self._worker.error.connect(self._on_analytics_error)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()

        self._refresh_btn.setText("Loading…")
        self._refresh_btn.setEnabled(False)

    def _on_analytics_ready(self, data: dict) -> None:
        self._refresh_btn.setText("⟳  Refresh")
        self._refresh_btn.setEnabled(True)
        self._populate(data)

    def _on_analytics_error(self, msg: str) -> None:
        logger.error("Analytics error: %s", msg)
        self._refresh_btn.setText("⟳  Refresh")
        self._refresh_btn.setEnabled(True)
        self._show_empty()

    # ------------------------------------------------------------------
    # Populating widgets
    # ------------------------------------------------------------------

    def _populate(self, data: dict) -> None:
        """Fill all widgets with analytics data."""
        total_sessions   = data.get("total_sessions", 0)
        total_objects    = data.get("total_objects", 0)
        successful       = data.get("successful_measurements", 0)
        failed           = data.get("failed_measurements", 0)
        success_rate     = data.get("success_rate", 0.0)
        calibrated       = data.get("calibrated_sessions", 0)

        # --- Summary cards ---
        if total_sessions == 0:
            for card in (
                self._card_sessions, self._card_objects, self._card_measured,
                self._card_failed, self._card_rate, self._card_calibrated,
            ):
                card.set_value("—")
        else:
            self._card_sessions.set_value(total_sessions)
            self._card_objects.set_value(total_objects)
            self._card_measured.set_success(successful)
            self._card_failed.set_error(failed) if failed else self._card_failed.set_value(0)
            self._card_rate.set_success(f"{success_rate:.1f}%")
            self._card_calibrated.set_value(calibrated)

        # --- Dimension statistics ---
        self._dim_table.setRowCount(0)
        dim_by_unit: dict = data.get("dimension_stats_by_unit", {})
        if not dim_by_unit:
            self._dim_table.setRowCount(1)
            cell = QTableWidgetItem("No successful measurements with known dimensions yet.")
            cell.setTextAlignment(Qt.AlignCenter)
            self._dim_table.setItem(0, 0, cell)
            self._dim_table.setSpan(0, 0, 1, 8)
        else:
            for unit, stats in dim_by_unit.items():
                r = self._dim_table.rowCount()
                self._dim_table.insertRow(r)
                self._dim_table.setItem(r, 0, QTableWidgetItem(unit))
                self._dim_table.setItem(r, 1, QTableWidgetItem(str(stats.get("count", 0))))
                self._dim_table.setItem(r, 2, QTableWidgetItem(
                    self._fmt_num(stats.get("avg_width"))))
                self._dim_table.setItem(r, 3, QTableWidgetItem(
                    self._fmt_num(stats.get("avg_height"))))
                self._dim_table.setItem(r, 4, QTableWidgetItem(
                    self._fmt_num(stats.get("avg_area"))))
                self._dim_table.setItem(r, 5, QTableWidgetItem(
                    self._fmt_num(stats.get("min_area"))))
                self._dim_table.setItem(r, 6, QTableWidgetItem(
                    self._fmt_num(stats.get("max_area"))))
                self._dim_table.setItem(r, 7, QTableWidgetItem(
                    stats.get("area_unit") or ""))

        # --- Method distribution ---
        self._method_table.setRowCount(0)
        method_data: dict = data.get("method_distribution", {})
        method_counts: dict = method_data.get("method_counts", {})
        total_m = method_data.get("total_sessions", 0)
        if not method_counts:
            self._method_table.setRowCount(1)
            cell = QTableWidgetItem("No sessions recorded yet.")
            cell.setTextAlignment(Qt.AlignCenter)
            self._method_table.setItem(0, 0, cell)
            self._method_table.setSpan(0, 0, 1, 3)
        else:
            percentages = method_data.get("percentages", {})
            for method, count in sorted(method_counts.items(), key=lambda x: -x[1]):
                r = self._method_table.rowCount()
                self._method_table.insertRow(r)
                self._method_table.setItem(r, 0, QTableWidgetItem(method.upper()))
                self._method_table.setItem(r, 1, QTableWidgetItem(str(count)))
                pct = percentages.get(method, 0.0)
                self._method_table.setItem(r, 2, QTableWidgetItem(f"{pct:.1f}%"))

        # --- Class distribution ---
        self._class_table.setRowCount(0)
        class_dist: dict = data.get("class_distribution", {})
        if not class_dist:
            self._class_table.setRowCount(1)
            cell = QTableWidgetItem("No YOLO detections recorded yet.")
            cell.setTextAlignment(Qt.AlignCenter)
            self._class_table.setItem(0, 0, cell)
            self._class_table.setSpan(0, 0, 1, 2)
        else:
            for cls_name, count in sorted(class_dist.items(), key=lambda x: -x[1]):
                r = self._class_table.rowCount()
                self._class_table.insertRow(r)
                self._class_table.setItem(r, 0, QTableWidgetItem(cls_name))
                self._class_table.setItem(r, 1, QTableWidgetItem(str(count)))

        # --- Recent activity ---
        self._activity_table.setRowCount(0)
        activity_data: dict = data.get("recent_activity", {})
        points: list = activity_data.get("data", [])
        if not points:
            self._activity_table.setRowCount(1)
            cell = QTableWidgetItem("No session activity in the last 30 days.")
            cell.setTextAlignment(Qt.AlignCenter)
            self._activity_table.setItem(0, 0, cell)
            self._activity_table.setSpan(0, 0, 1, 2)
        else:
            # Show newest first
            for point in reversed(points):
                ts = point.get("timestamp", "")
                cnt = point.get("count", 0)
                try:
                    dt = datetime.fromisoformat(ts)
                    ts = dt.strftime("%Y-%m-%d")
                except Exception:
                    pass
                r = self._activity_table.rowCount()
                self._activity_table.insertRow(r)
                self._activity_table.setItem(r, 0, QTableWidgetItem(ts))
                self._activity_table.setItem(r, 1, QTableWidgetItem(str(cnt)))

    def _show_empty(self) -> None:
        """Reset all widgets to empty / no-data state."""
        for card in (
            self._card_sessions, self._card_objects, self._card_measured,
            self._card_failed, self._card_rate, self._card_calibrated,
        ):
            card.set_value("—")
        for tbl in (
            self._dim_table, self._method_table,
            self._class_table, self._activity_table,
        ):
            tbl.setRowCount(0)

    @staticmethod
    def _fmt_num(value) -> str:
        if value is None:
            return "—"
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "—"
