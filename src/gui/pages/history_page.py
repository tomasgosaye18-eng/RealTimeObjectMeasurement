"""
history_page.py
===============
Measurement History page — Phase 10 GUI integration.

Displays all stored measurement sessions in a searchable, filterable
table. Users can view session details, export data, and delete records.
"""

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal, QObject
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QComboBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QScrollArea, QFrame, QDialog, QDialogButtonBox,
    QMessageBox, QDateEdit, QCheckBox, QSplitter, QTextEdit,
    QAbstractItemView, QSizePolicy,
)
from PySide6.QtCore import QDate

from ..styles.colors import COLORS
from ..styles.theme import SPACING, TYPOGRAPHY
from ..utils.ui_helpers import UIHelpers

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Background worker for database queries
# ---------------------------------------------------------------------------

class HistoryLoadWorker(QObject):
    """Load history records in a background thread."""

    finished = Signal(list, int)   # (sessions_as_dicts, total_count)
    error = Signal(str)

    def __init__(
        self,
        db_manager,
        name_query: str = "",
        detection_method: str = "",
        status: str = "",
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        page: int = 1,
        page_size: int = 50,
    ):
        super().__init__()
        self._db = db_manager
        self._name_query = name_query
        self._detection_method = detection_method
        self._status = status
        self._date_from = date_from
        self._date_to = date_to
        self._page = page
        self._page_size = page_size

    def run(self) -> None:
        """Execute the query and emit results."""
        try:
            from src.history import HistoryService
            service = HistoryService(self._db)
            sessions, total = service.filter_sessions(
                name_query=self._name_query or None,
                detection_method=self._detection_method or None,
                status=self._status or None,
                date_from=self._date_from,
                date_to=self._date_to,
                page=self._page,
                page_size=self._page_size,
            )
            # Convert ORM objects to plain dicts before leaving the thread
            dicts = [s.as_dict() for s in sessions]
            self.finished.emit(dicts, total)
        except Exception as e:
            logger.error("History load failed: %s", e)
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Background worker for session deletion (Phase 11)
# ---------------------------------------------------------------------------

class _DeleteSessionWorker(QObject):
    """Delete a session (and its cascaded records) off the GUI thread."""

    finished = Signal(str)   # human-readable result message
    error = Signal(str)

    def __init__(self, db_manager, session_id: str):
        super().__init__()
        self._db = db_manager
        self._session_id = session_id

    def run(self) -> None:
        try:
            from src.history import HistoryService
            service = HistoryService(self._db)
            success, msg = service.delete_session(self._session_id)
            if success:
                self.finished.emit(msg)
            else:
                self.error.emit(msg)
        except Exception as e:
            logger.error("History delete failed: %s", e)
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Session Detail Dialog
# ---------------------------------------------------------------------------

class SessionDetailDialog(QDialog):
    """Modal dialog showing full detail for a single session."""

    def __init__(self, session_data: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Session Detail")
        self.resize(760, 580)
        self._data = session_data
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(SPACING.SECTION_SPACING)
        layout.setContentsMargins(16, 16, 16, 16)

        session = self._data.get("session", {})

        # Title
        name = session.get("name", "Unknown")
        title = UIHelpers.create_label(f"Session: {name}", "heading")
        layout.addWidget(title)

        layout.addWidget(UIHelpers.create_separator())

        # Session info table
        info_frame = UIHelpers.create_card_widget()
        info_layout = QVBoxLayout(info_frame)
        info_layout.addWidget(UIHelpers.create_label("Session Information", "secondary"))

        rows = [
            ("Session ID", session.get("session_id", "")),
            ("Created", self._fmt_dt(session.get("created_at", ""))),
            ("Source Type", session.get("source_type", "").capitalize()),
            ("Source Path", session.get("source_path") or "—"),
            ("Detection Method", session.get("detection_method", "").upper()),
            ("Total Objects", str(session.get("total_objects", 0))),
            ("Measured", str(session.get("measured_count", 0))),
            ("Failed", str(session.get("failed_count", 0))),
            ("Status", session.get("status", "").capitalize()),
            ("Notes", session.get("notes") or "—"),
        ]

        cal = self._data.get("calibration")
        if cal:
            rows.append(("Calibration", f"{cal.get('name','')} ({cal.get('method','')}, {cal.get('unit','')})"))
        else:
            rows.append(("Calibration", "None"))

        for label, value in rows:
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 2, 0, 2)
            lbl = UIHelpers.create_label(label + ":", "secondary")
            lbl.setFixedWidth(130)
            val = UIHelpers.create_label(str(value))
            val.setWordWrap(True)
            row_l.addWidget(lbl)
            row_l.addWidget(val, 1)
            info_layout.addWidget(row_w)

        layout.addWidget(info_frame)

        # Measurements table
        measurements = self._data.get("measurements", [])
        if measurements:
            layout.addWidget(UIHelpers.create_label(
                f"Object Measurements ({len(measurements)} objects)", "secondary"
            ))
            tbl = self._build_measurement_table(measurements)
            layout.addWidget(tbl)

        # Close button
        btns = QDialogButtonBox(QDialogButtonBox.Close)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _build_measurement_table(self, measurements: list) -> QTableWidget:
        cols = ["ID", "Class", "Width", "Height", "Area", "Unit", "Status"]
        tbl = QTableWidget(len(measurements), len(cols))
        tbl.setHorizontalHeaderLabels(cols)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl.setAlternatingRowColors(True)
        tbl.setMaximumHeight(240)
        tbl.setStyleSheet("")   # applied by refresh_colors

        for row, m in enumerate(measurements):
            def _cell(v):
                return "" if v is None else str(v)
            tbl.setItem(row, 0, QTableWidgetItem(_cell(m.get("object_id"))))
            tbl.setItem(row, 1, QTableWidgetItem(_cell(m.get("class_name") or "—")))
            w = m.get("width")
            h = m.get("height")
            a = m.get("area")
            tbl.setItem(row, 2, QTableWidgetItem(f"{w:.2f}" if w is not None else "—"))
            tbl.setItem(row, 3, QTableWidgetItem(f"{h:.2f}" if h is not None else "—"))
            tbl.setItem(row, 4, QTableWidgetItem(f"{a:.2f}" if a is not None else "—"))
            tbl.setItem(row, 5, QTableWidgetItem(_cell(m.get("length_unit"))))
            tbl.setItem(row, 6, QTableWidgetItem(_cell(m.get("measurement_status"))))

        return tbl

    def _fmt_dt(self, iso: str) -> str:
        if not iso:
            return "—"
        try:
            dt = datetime.fromisoformat(iso)
            return dt.strftime("%Y-%m-%d  %H:%M:%S")
        except Exception:
            return iso


# ---------------------------------------------------------------------------
# History Page
# ---------------------------------------------------------------------------

class HistoryPage(QWidget):
    """
    Measurement History page.

    Displays all stored measurement sessions with search, date/method/status
    filters, pagination, detail view, export, and delete actions.
    """

    # Columns in the sessions table
    _COLUMNS = [
        "Session ID", "Name", "Date", "Method",
        "Objects", "Measured", "Calibrated", "Status",
    ]

    def __init__(self, app_controller, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._controller = app_controller
        self._db_manager = None          # Initialized lazily on first load
        self._sessions: List[Dict] = []
        self._total_count = 0
        self._current_page = 1
        self._page_size = 50
        self._worker: Optional[HistoryLoadWorker] = None
        self._thread: Optional[QThread] = None
        self._delete_worker = None       # Phase 11 — background delete
        self._delete_thread: Optional[QThread] = None

        self._setup_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(SPACING.PAGE_SPACING)
        layout.setContentsMargins(
            SPACING.PAGE_SPACING, SPACING.PAGE_SPACING,
            SPACING.PAGE_SPACING, SPACING.PAGE_SPACING,
        )

        # Page title row
        title_row = QHBoxLayout()
        title_row.addWidget(UIHelpers.create_label("Measurement History", "title"))
        title_row.addStretch()

        self._refresh_btn = UIHelpers.create_button("⟳  Refresh", "secondary")
        self._refresh_btn.setFixedWidth(100)
        self._refresh_btn.clicked.connect(self._load_sessions)
        title_row.addWidget(self._refresh_btn)
        layout.addLayout(title_row)

        # Search + filter row
        layout.addWidget(self._build_filter_bar())

        # Sessions table
        layout.addWidget(self._build_table(), stretch=1)

        # Pagination + action row
        layout.addWidget(self._build_bottom_bar())

    def _build_filter_bar(self) -> QWidget:
        bar = UIHelpers.create_card_widget()
        outer = QVBoxLayout(bar)
        outer.setSpacing(8)
        outer.setContentsMargins(12, 10, 12, 10)

        # ── Row 1: Search · Method · Status ──────────────────────────────
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        row1.addWidget(UIHelpers.create_label("Search:", "secondary"))
        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Session name…")
        self._search_edit.setFixedWidth(180)
        self._search_edit.returnPressed.connect(self._on_filter_changed)
        row1.addWidget(self._search_edit)

        row1.addSpacing(8)
        row1.addWidget(UIHelpers.create_label("Method:", "secondary"))
        self._method_combo = QComboBox()
        self._method_combo.addItems(["All", "contour", "yolo", "unknown"])
        self._method_combo.setFixedWidth(110)
        self._method_combo.setFixedHeight(28)
        self._method_combo.currentIndexChanged.connect(self._on_filter_changed)
        row1.addWidget(self._method_combo)

        row1.addSpacing(8)
        row1.addWidget(UIHelpers.create_label("Status:", "secondary"))
        self._status_combo = QComboBox()
        self._status_combo.addItems(["All", "complete", "partial", "error", "active"])
        self._status_combo.setFixedWidth(110)
        self._status_combo.setFixedHeight(28)
        self._status_combo.currentIndexChanged.connect(self._on_filter_changed)
        row1.addWidget(self._status_combo)

        row1.addStretch()
        outer.addLayout(row1)

        # ── Row 2: Dates · Search · Clear ────────────────────────────────
        row2 = QHBoxLayout()
        row2.setSpacing(8)

        self._use_dates = QCheckBox("Use dates")
        self._use_dates.stateChanged.connect(self._on_filter_changed)
        row2.addWidget(self._use_dates)

        row2.addWidget(UIHelpers.create_label("From:", "secondary"))
        self._date_from = QDateEdit()
        self._date_from.setCalendarPopup(True)
        self._date_from.setDisplayFormat("yyyy-MM-dd")
        self._date_from.setDate(QDate.currentDate().addDays(-30))
        self._date_from.setFixedWidth(120)
        self._date_from.setFixedHeight(28)
        row2.addWidget(self._date_from)

        row2.addWidget(UIHelpers.create_label("To:", "secondary"))
        self._date_to = QDateEdit()
        self._date_to.setCalendarPopup(True)
        self._date_to.setDisplayFormat("yyyy-MM-dd")
        self._date_to.setDate(QDate.currentDate())
        self._date_to.setFixedWidth(120)
        self._date_to.setFixedHeight(28)
        row2.addWidget(self._date_to)

        row2.addStretch()

        self._search_btn = UIHelpers.create_button("Search", "primary")
        self._search_btn.setFixedWidth(80)
        self._search_btn.clicked.connect(self._on_filter_changed)
        row2.addWidget(self._search_btn)

        self._clear_btn = UIHelpers.create_button("Clear", "secondary")
        self._clear_btn.setFixedWidth(70)
        self._clear_btn.clicked.connect(self._on_clear_filters)
        row2.addWidget(self._clear_btn)

        outer.addLayout(row2)
        return bar

    def _build_table(self) -> QTableWidget:
        self._table = QTableWidget(0, len(self._COLUMNS))
        self._table.setHorizontalHeaderLabels(self._COLUMNS)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setAlternatingRowColors(True)
        self._table.setWordWrap(False)
        self._table.doubleClicked.connect(self._on_view_detail)

        # Set sensible column widths
        self._table.setColumnWidth(0, 160)
        self._table.setColumnWidth(1, 180)
        self._table.setColumnWidth(2, 140)
        self._table.setColumnWidth(3, 90)
        self._table.setColumnWidth(4, 70)
        self._table.setColumnWidth(5, 80)
        self._table.setColumnWidth(6, 85)
        self._table.setColumnWidth(7, 90)

        self._table.setStyleSheet("")   # applied by refresh_colors

        return self._table

    def _build_bottom_bar(self) -> QWidget:
        bar = QWidget()
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(0, 4, 0, 0)
        bl.setSpacing(SPACING.SECTION_SPACING)

        # Pagination info
        self._count_label = UIHelpers.create_label("No records", "secondary")
        bl.addWidget(self._count_label)

        # Page controls
        self._prev_btn = UIHelpers.create_button("← Prev", "secondary")
        self._prev_btn.setFixedWidth(80)
        self._prev_btn.clicked.connect(self._on_prev_page)
        bl.addWidget(self._prev_btn)

        self._page_label = UIHelpers.create_label("Page 1", "secondary")
        bl.addWidget(self._page_label)

        self._next_btn = UIHelpers.create_button("Next →", "secondary")
        self._next_btn.setFixedWidth(80)
        self._next_btn.clicked.connect(self._on_next_page)
        bl.addWidget(self._next_btn)

        bl.addStretch()

        # Action buttons
        self._detail_btn = UIHelpers.create_button("👁  View Detail", "secondary")
        self._detail_btn.clicked.connect(self._on_view_detail)
        bl.addWidget(self._detail_btn)

        self._export_btn = UIHelpers.create_button("📤  Export", "secondary")
        self._export_btn.clicked.connect(self._on_export)
        bl.addWidget(self._export_btn)

        self._delete_btn = UIHelpers.create_button("🗑  Delete", "danger")
        self._delete_btn.clicked.connect(self._on_delete)
        bl.addWidget(self._delete_btn)

        return bar

    # ------------------------------------------------------------------
    # Page lifecycle
    # ------------------------------------------------------------------

    def showEvent(self, event) -> None:
        """Load data when page becomes visible."""
        super().showEvent(event)
        self._ensure_db()
        self._load_sessions()

    def refresh_colors(self, _mode: str = "") -> None:
        """Re-apply table stylesheets after a theme switch."""
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        tbl_style = f"""
            QTableWidget {{
                background: {C.BACKGROUND_LIGHT};
                color: {C.TEXT_PRIMARY};
                gridline-color: {C.BORDER_SUBTLE};
                alternate-background-color: {C.BACKGROUND_HOVER};
                font-size: 9pt;
            }}
            QHeaderView::section {{
                background: {C.BACKGROUND_MEDIUM};
                color: {C.TEXT_SECONDARY};
                padding: 4px;
                border: none;
                font-weight: bold;
            }}
            QTableWidget::item:alternate {{
                background: {C.BACKGROUND_HOVER};
            }}
        """
        for attr in ("_filter_table", "_table"):
            tbl = getattr(self, attr, None)
            if tbl is not None:
                tbl.setStyleSheet(tbl_style)

    def cleanup(self) -> None:
        """Stop any running background thread."""
        if self._thread and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(2000)
        if self._delete_thread and self._delete_thread.isRunning():
            self._delete_thread.quit()
            self._delete_thread.wait(2000)

    # ------------------------------------------------------------------
    # Database initialization
    # ------------------------------------------------------------------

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

    def _load_sessions(self) -> None:
        """Start a background load of sessions matching current filters."""
        if self._db_manager is None:
            self._populate_table([], 0)
            return

        # Abort previous thread if running
        if self._thread and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1000)

        # Gather filters
        name_query = self._search_edit.text().strip()
        method = self._method_combo.currentText()
        method = "" if method == "All" else method
        status = self._status_combo.currentText()
        status = "" if status == "All" else status

        date_from = None
        date_to = None
        if self._use_dates.isChecked():
            qd_from = self._date_from.date()
            qd_to = self._date_to.date()
            date_from = datetime(qd_from.year(), qd_from.month(), qd_from.day())
            date_to = datetime(qd_to.year(), qd_to.month(), qd_to.day(), 23, 59, 59)

        # Build worker
        self._worker = HistoryLoadWorker(
            self._db_manager,
            name_query=name_query,
            detection_method=method,
            status=status,
            date_from=date_from,
            date_to=date_to,
            page=self._current_page,
            page_size=self._page_size,
        )
        self._thread = QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_load_finished)
        self._worker.error.connect(self._on_load_error)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()

        self._refresh_btn.setText("Loading…")
        self._refresh_btn.setEnabled(False)

    def _on_load_finished(self, dicts: list, total: int) -> None:
        """Handle loaded sessions."""
        self._sessions = dicts
        self._total_count = total
        self._populate_table(dicts, total)
        self._refresh_btn.setText("⟳  Refresh")
        self._refresh_btn.setEnabled(True)

    def _on_load_error(self, msg: str) -> None:
        """Handle load error."""
        logger.error("History load error: %s", msg)
        self._populate_table([], 0)
        self._refresh_btn.setText("⟳  Refresh")
        self._refresh_btn.setEnabled(True)

    # ------------------------------------------------------------------
    # Table population
    # ------------------------------------------------------------------

    def _populate_table(self, sessions: list, total: int) -> None:
        """Fill the table with session rows."""
        self._table.setRowCount(0)
        self._sessions = sessions

        for row_idx, s in enumerate(sessions):
            self._table.insertRow(row_idx)

            # Session ID (truncated)
            sid = s.get("session_id", "")
            self._table.setItem(row_idx, 0, QTableWidgetItem(sid[:20] + "…" if len(sid) > 20 else sid))

            # Name
            self._table.setItem(row_idx, 1, QTableWidgetItem(s.get("name", "")))

            # Date
            self._table.setItem(row_idx, 2, QTableWidgetItem(
                self._fmt_dt(s.get("created_at", ""))
            ))

            # Method
            self._table.setItem(row_idx, 3, QTableWidgetItem(
                s.get("detection_method", "").upper()
            ))

            # Objects
            self._table.setItem(row_idx, 4, QTableWidgetItem(
                str(s.get("total_objects", 0))
            ))

            # Measured
            self._table.setItem(row_idx, 5, QTableWidgetItem(
                str(s.get("measured_count", 0))
            ))

            # Calibrated
            cal = "✓ Yes" if s.get("calibration_id") else "✗ No"
            self._table.setItem(row_idx, 6, QTableWidgetItem(cal))

            # Status
            self._table.setItem(row_idx, 7, QTableWidgetItem(
                s.get("status", "").capitalize()
            ))

        # Pagination info
        pages = max(1, (total + self._page_size - 1) // self._page_size)
        self._count_label.setText(
            f"{total} session(s) found — Page {self._current_page} of {pages}"
        )
        self._page_label.setText(f"Page {self._current_page}")
        self._prev_btn.setEnabled(self._current_page > 1)
        self._next_btn.setEnabled(self._current_page < pages)

        if not sessions:
            self._table.setRowCount(1)
            empty = QTableWidgetItem("No sessions found. Run a measurement to save your first session.")
            empty.setTextAlignment(Qt.AlignCenter)
            self._table.setItem(0, 0, empty)
            self._table.setSpan(0, 0, 1, len(self._COLUMNS))

    # ------------------------------------------------------------------
    # Filter handlers
    # ------------------------------------------------------------------

    def _on_filter_changed(self) -> None:
        self._current_page = 1
        self._load_sessions()

    def _on_clear_filters(self) -> None:
        self._search_edit.clear()
        self._method_combo.setCurrentIndex(0)
        self._status_combo.setCurrentIndex(0)
        self._use_dates.setChecked(False)
        self._current_page = 1
        self._load_sessions()

    # ------------------------------------------------------------------
    # Pagination
    # ------------------------------------------------------------------

    def _on_prev_page(self) -> None:
        if self._current_page > 1:
            self._current_page -= 1
            self._load_sessions()

    def _on_next_page(self) -> None:
        pages = max(1, (self._total_count + self._page_size - 1) // self._page_size)
        if self._current_page < pages:
            self._current_page += 1
            self._load_sessions()

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _selected_session(self) -> Optional[Dict]:
        """Return the dict for the currently selected table row."""
        row = self._table.currentRow()
        if row < 0 or row >= len(self._sessions):
            return None
        return self._sessions[row]

    def _on_view_detail(self) -> None:
        s = self._selected_session()
        if s is None:
            QMessageBox.information(self, "No Selection", "Select a session row first.")
            return
        if self._db_manager is None:
            return
        try:
            from src.history import HistoryService
            service = HistoryService(self._db_manager)
            detail = service.get_session_detail(s.get("session_id", ""))
            if detail is None:
                QMessageBox.warning(self, "Not Found", "Session detail could not be loaded.")
                return
            dlg = SessionDetailDialog(detail, self)
            dlg.exec()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load detail:\n{e}")

    def _on_export(self) -> None:
        s = self._selected_session()
        if s is None:
            QMessageBox.information(self, "No Selection", "Select a session row first.")
            return
        if self._db_manager is None:
            return

        # Choose format
        from PySide6.QtWidgets import QInputDialog
        fmt, ok = QInputDialog.getItem(
            self, "Export Format",
            "Select export format:",
            ["CSV", "Excel (XLSX)", "JSON"],
            0, False,
        )
        if not ok:
            return

        try:
            from src.export import ExportManager
            exporter = ExportManager(self._db_manager)
            session_id = s.get("session_id", "")

            if fmt == "CSV":
                result = exporter.export_to_csv(session_id)
                msg = f"CSV exported to:\n{list(result.values())[0].parent}" if result else "Export failed."
            elif fmt == "Excel (XLSX)":
                path = exporter.export_to_excel(session_id)
                msg = f"Excel exported to:\n{path}" if path else "Export failed."
            else:
                path = exporter.export_to_json(session_id)
                msg = f"JSON exported to:\n{path}" if path else "Export failed."

            QMessageBox.information(self, "Export Complete", msg)

        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Export failed:\n{e}")

    def _on_delete(self) -> None:
        s = self._selected_session()
        if s is None:
            QMessageBox.information(self, "No Selection", "Select a session row first.")
            return
        if self._db_manager is None:
            return

        name = s.get("name", s.get("session_id", ""))
        reply = QMessageBox.question(
            self,
            "Confirm Deletion",
            f"Delete session '{name}'?\n\nThis will remove all measurements and "
            f"detection records for this session. This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        # Run deletion in a background worker so the GUI stays responsive
        # (Phase 11: avoid blocking the main thread on cascade deletes).
        self._delete_worker = _DeleteSessionWorker(
            self._db_manager, s.get("session_id", "")
        )
        self._delete_thread = QThread()
        self._delete_worker.moveToThread(self._delete_thread)
        self._delete_thread.started.connect(self._delete_worker.run)
        self._delete_worker.finished.connect(self._on_delete_done)
        self._delete_worker.error.connect(self._on_delete_error)
        self._delete_worker.finished.connect(self._delete_thread.quit)
        self._delete_worker.finished.connect(self._delete_worker.deleteLater)
        self._delete_thread.finished.connect(self._delete_thread.deleteLater)
        self._delete_thread.start()

    def _on_delete_done(self, msg: str) -> None:
        QMessageBox.information(self, "Deleted", msg)
        self._load_sessions()

    def _on_delete_error(self, msg: str) -> None:
        QMessageBox.critical(self, "Delete Failed", f"Delete failed:\n{msg}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fmt_dt(iso: str) -> str:
        if not iso:
            return "—"
        try:
            dt = datetime.fromisoformat(iso)
            return dt.strftime("%Y-%m-%d  %H:%M")
        except Exception:
            return iso
