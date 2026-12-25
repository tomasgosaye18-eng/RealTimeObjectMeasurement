"""
reports_page.py
===============
Reports page — Phase 10 GUI integration.

Allows users to:
- Select a measurement session
- Generate a PDF report
- Export to CSV, Excel, or JSON
- View, open, and manage previously generated reports
- Open the reports/exports output directory
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, QThread, Signal, QObject
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QFrame, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QScrollArea, QMessageBox, QButtonGroup,
    QRadioButton, QGroupBox,
)

from ..styles.colors import COLORS
from ..styles.theme import SPACING
from ..utils.ui_helpers import UIHelpers

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Background workers
# ---------------------------------------------------------------------------

class SessionListWorker(QObject):
    """Load session list for the selector combo."""

    finished = Signal(list)   # list of dicts
    error = Signal(str)

    def __init__(self, db_manager):
        super().__init__()
        self._db = db_manager

    def run(self) -> None:
        try:
            from src.history import HistoryService
            service = HistoryService(self._db)
            sessions, _ = service.get_recent_sessions(page=1, page_size=200)
            self.finished.emit([s.as_dict() for s in sessions])
        except Exception as e:
            self.error.emit(str(e))


class ReportGenerateWorker(QObject):
    """Generate a report/export in a background thread."""

    finished = Signal(str, str)   # (output_path_str, format_label)
    error = Signal(str)

    def __init__(self, db_manager, session_id: str, fmt: str):
        super().__init__()
        self._db = db_manager
        self._session_id = session_id
        self._fmt = fmt   # 'pdf' | 'csv' | 'excel' | 'json'

    def run(self) -> None:
        try:
            if self._fmt == "pdf":
                from src.reports import ReportGenerator, ReportConfig
                from config.settings import PROJECT_ROOT
                config = ReportConfig(output_dir=PROJECT_ROOT / "results" / "reports")
                generator = ReportGenerator(self._db, config)
                path = generator.generate_pdf_report(self._session_id, save_to_db=True)
                self.finished.emit(str(path) if path else "", "PDF Report")

            elif self._fmt == "csv":
                from src.export import ExportManager
                from config.settings import PROJECT_ROOT
                manager = ExportManager(self._db, output_dir=PROJECT_ROOT / "results" / "exports")
                result = manager.export_to_csv(self._session_id)
                if result:
                    # Return the measurements file path as representative
                    path = result.get("measurements", list(result.values())[0])
                    self.finished.emit(str(path.parent), "CSV Export")
                else:
                    self.error.emit("CSV export returned no files.")

            elif self._fmt == "excel":
                from src.export import ExportManager
                from config.settings import PROJECT_ROOT
                manager = ExportManager(self._db, output_dir=PROJECT_ROOT / "results" / "exports")
                path = manager.export_to_excel(self._session_id)
                self.finished.emit(str(path) if path else "", "Excel Export")

            elif self._fmt == "json":
                from src.export import ExportManager
                from config.settings import PROJECT_ROOT
                manager = ExportManager(self._db, output_dir=PROJECT_ROOT / "results" / "exports")
                path = manager.export_to_json(self._session_id)
                self.finished.emit(str(path) if path else "", "JSON Export")

            else:
                self.error.emit(f"Unknown format: {self._fmt}")

        except Exception as e:
            logger.error("Report/export generation failed: %s", e)
            self.error.emit(str(e))


# ---------------------------------------------------------------------------
# Reports Page
# ---------------------------------------------------------------------------

class ReportsPage(QWidget):
    """
    Reports & Export page.

    Layout
    ------
    Top section : Session selector + format selector + action buttons
    Bottom section : Previous reports table + file management buttons
    """

    _REPORT_COLUMNS = ["Format", "Report / Export Name", "Generated", "File Exists"]

    def __init__(self, app_controller, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._controller = app_controller
        self._db_manager = None
        self._sessions: List[Dict] = []
        self._reports: List[Dict] = []
        self._worker: Optional[QObject] = None
        self._thread: Optional[QThread] = None
        self._setup_ui()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(SPACING.PAGE_SPACING)
        layout.setContentsMargins(
            SPACING.PAGE_SPACING, SPACING.PAGE_SPACING,
            SPACING.PAGE_SPACING, SPACING.PAGE_SPACING,
        )

        # Title
        title_row = QHBoxLayout()
        title_row.addWidget(UIHelpers.create_label("Reports & Export", "title"))
        title_row.addStretch()
        self._refresh_reports_btn = UIHelpers.create_button("⟳  Refresh", "secondary")
        self._refresh_reports_btn.setFixedWidth(100)
        self._refresh_reports_btn.clicked.connect(self._load_all_reports)
        title_row.addWidget(self._refresh_reports_btn)
        layout.addLayout(title_row)

        layout.addWidget(UIHelpers.create_label(
            "Generate professional PDF reports or export measurement data to CSV, "
            "Excel, or JSON.",
            "secondary",
        ))

        # --- Generate section ---
        layout.addWidget(UIHelpers.create_label("Generate Report / Export", "heading"))
        layout.addWidget(self._build_generate_panel())

        # --- Previous reports section ---
        layout.addWidget(UIHelpers.create_separator())
        layout.addWidget(UIHelpers.create_label("Previously Generated Files", "heading"))
        layout.addWidget(self._build_reports_table(), stretch=1)
        layout.addWidget(self._build_reports_actions())

        layout.addStretch()

        scroll.setWidget(content)
        main = QVBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        main.addWidget(scroll)

    def _build_generate_panel(self) -> QWidget:
        panel = UIHelpers.create_card_widget()
        pl = QVBoxLayout(panel)
        pl.setSpacing(SPACING.SECTION_SPACING)
        pl.setContentsMargins(16, 14, 16, 14)

        # Session selector row
        row1 = QHBoxLayout()
        row1.setSpacing(12)
        row1.addWidget(UIHelpers.create_label("Session:", "secondary"))
        self._session_combo = QComboBox()
        self._session_combo.setMinimumWidth(380)
        self._session_combo.addItem("— Loading sessions… —")
        row1.addWidget(self._session_combo, 1)

        self._reload_sessions_btn = UIHelpers.create_button("⟳", "secondary")
        self._reload_sessions_btn.setFixedWidth(36)
        self._reload_sessions_btn.setToolTip("Reload session list")
        self._reload_sessions_btn.clicked.connect(self._load_sessions)
        row1.addWidget(self._reload_sessions_btn)
        pl.addLayout(row1)

        # Format selection row
        row2 = QHBoxLayout()
        row2.setSpacing(12)
        row2.addWidget(UIHelpers.create_label("Format:", "secondary"))

        fmt_group = QGroupBox()
        self._fmt_group = fmt_group
        fmt_group.setStyleSheet("")   # applied by refresh_colors
        fmt_layout = QHBoxLayout(fmt_group)
        fmt_layout.setSpacing(16)

        self._btn_grp = QButtonGroup(self)
        for fmt_id, label in [
            ("pdf",   "📄  PDF Report"),
            ("excel", "📊  Excel"),
            ("csv",   "🗒  CSV"),
            ("json",  "{ }  JSON"),
        ]:
            rb = QRadioButton(label)
            rb.setStyleSheet("")   # inherits from global QSS
            if fmt_id == "pdf":
                rb.setChecked(True)
            rb.setProperty("fmt_id", fmt_id)
            self._btn_grp.addButton(rb)
            fmt_layout.addWidget(rb)

        row2.addWidget(fmt_group)
        row2.addStretch()
        pl.addLayout(row2)

        # Generate button
        row3 = QHBoxLayout()
        self._generate_btn = UIHelpers.create_button("▶  Generate", "primary")
        self._generate_btn.setFixedWidth(140)
        self._generate_btn.clicked.connect(self._on_generate)
        row3.addWidget(self._generate_btn)

        self._status_lbl = UIHelpers.create_label("", "secondary")
        row3.addWidget(self._status_lbl)
        row3.addStretch()
        pl.addLayout(row3)

        return panel

    def _build_reports_table(self) -> QTableWidget:
        self._reports_table = QTableWidget(0, len(self._REPORT_COLUMNS))
        self._reports_table.setHorizontalHeaderLabels(self._REPORT_COLUMNS)
        self._reports_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self._reports_table.horizontalHeader().setStretchLastSection(True)
        self._reports_table.verticalHeader().setVisible(False)
        self._reports_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._reports_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._reports_table.setAlternatingRowColors(True)
        self._reports_table.setMaximumHeight(280)
        self._reports_table.setColumnWidth(0, 80)
        self._reports_table.setColumnWidth(1, 300)
        self._reports_table.setColumnWidth(2, 140)
        self._reports_table.setColumnWidth(3, 90)
        self._reports_table.setStyleSheet("")   # applied by refresh_colors
        return self._reports_table

    def _build_reports_actions(self) -> QWidget:
        bar = QWidget()
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(0, 4, 0, 0)
        bl.setSpacing(SPACING.SECTION_SPACING)

        self._open_file_btn = UIHelpers.create_button("📂  Open File", "secondary")
        self._open_file_btn.clicked.connect(self._on_open_file)
        bl.addWidget(self._open_file_btn)

        self._open_dir_btn = UIHelpers.create_button("📁  Open Output Folder", "secondary")
        self._open_dir_btn.clicked.connect(self._on_open_directory)
        bl.addWidget(self._open_dir_btn)

        bl.addStretch()
        return bar

    # ------------------------------------------------------------------
    # Page lifecycle
    # ------------------------------------------------------------------

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._ensure_db()
        self._load_sessions()
        self._load_all_reports()

    def refresh_colors(self, _mode: str = "") -> None:
        """Re-apply inline stylesheets after theme switch."""
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        tbl_style = f"""
            QTableWidget {{
                background: {C.BACKGROUND_LIGHT};
                color: {C.TEXT_PRIMARY};
                gridline-color: {C.BORDER_SUBTLE};
                font-size: 9pt; border: none;
            }}
            QHeaderView::section {{
                background: {C.BACKGROUND_MEDIUM};
                color: {C.ACCENT_PRIMARY};
                padding: 5px 8px; border: none; font-weight: bold;
            }}
            QTableWidget::item:alternate {{ background: {C.BACKGROUND_HOVER}; }}
            QTableWidget::item:selected {{
                background: {C.ACCENT_PRIMARY}; color: {C.TEXT_INVERTED};
            }}
        """
        fmt_style = f"""
            QGroupBox {{
                border: 1px solid {C.BORDER_SUBTLE};
                border-radius: 6px; padding: 4px 10px; color: {C.TEXT_SECONDARY};
            }}
        """
        if hasattr(self, "_reports_table"):
            self._reports_table.setStyleSheet(tbl_style)
        if hasattr(self, "_fmt_group"):
            self._fmt_group.setStyleSheet(fmt_style)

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

    # ------------------------------------------------------------------
    # Session loader
    # ------------------------------------------------------------------

    def _load_sessions(self) -> None:
        if self._db_manager is None:
            return
        worker = SessionListWorker(self._db_manager)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_sessions_loaded)
        worker.finished.connect(thread.quit)
        worker.error.connect(lambda e: logger.error("Session list error: %s", e))
        worker.error.connect(thread.quit)
        thread.start()
        self._reload_sessions_btn.setEnabled(False)
        # Keep reference to prevent GC
        self._session_loader = (worker, thread)

    def _on_sessions_loaded(self, sessions: list) -> None:
        self._sessions = sessions
        self._reload_sessions_btn.setEnabled(True)
        self._session_combo.clear()
        if not sessions:
            self._session_combo.addItem("— No sessions found —")
            return
        for s in sessions:
            from datetime import datetime
            try:
                dt = datetime.fromisoformat(s.get("created_at", ""))
                date_str = dt.strftime("%Y-%m-%d %H:%M")
            except Exception:
                date_str = s.get("created_at", "")
            label = f"{s.get('name', '')}   [{s.get('detection_method','').upper()}]   {date_str}"
            self._session_combo.addItem(label, userData=s.get("session_id", ""))

    # ------------------------------------------------------------------
    # Reports table loader
    # ------------------------------------------------------------------

    def _load_all_reports(self) -> None:
        if self._db_manager is None:
            return
        try:
            from src.reports import ReportManager
            manager = ReportManager(self._db_manager)
            reports, _ = manager.get_all_reports(page=1, page_size=200)
            self._reports = reports
            self._populate_reports_table(reports)
        except Exception as e:
            logger.error("Failed to load reports: %s", e)

    def _populate_reports_table(self, reports: list) -> None:
        self._reports_table.setRowCount(0)
        if not reports:
            self._reports_table.setRowCount(1)
            cell = QTableWidgetItem("No reports generated yet.")
            cell.setTextAlignment(Qt.AlignCenter)
            self._reports_table.setItem(0, 0, cell)
            self._reports_table.setSpan(0, 0, 1, len(self._REPORT_COLUMNS))
            return

        from datetime import datetime
        for r in reports:
            row = self._reports_table.rowCount()
            self._reports_table.insertRow(row)
            self._reports_table.setItem(row, 0, QTableWidgetItem(
                r.get("report_format", "").upper()
            ))
            self._reports_table.setItem(row, 1, QTableWidgetItem(
                r.get("report_name", "")
            ))
            ts = r.get("created_at", "")
            try:
                ts = datetime.fromisoformat(ts).strftime("%Y-%m-%d  %H:%M")
            except Exception:
                pass
            self._reports_table.setItem(row, 2, QTableWidgetItem(ts))
            exists = "✓ Yes" if r.get("exists", False) else "✗ Missing"
            self._reports_table.setItem(row, 3, QTableWidgetItem(exists))

    # ------------------------------------------------------------------
    # Generate action
    # ------------------------------------------------------------------

    def _on_generate(self) -> None:
        if self._db_manager is None:
            QMessageBox.warning(self, "Database Error", "Database not initialized.")
            return

        # Get selected session
        idx = self._session_combo.currentIndex()
        if idx < 0 or not self._sessions:
            QMessageBox.information(
                self, "No Session", "Please select a measurement session."
            )
            return

        session_id = self._session_combo.itemData(idx)
        if not session_id:
            QMessageBox.information(
                self, "No Session", "Please select a valid measurement session."
            )
            return

        # Determine format
        fmt = "pdf"
        for btn in self._btn_grp.buttons():
            if btn.isChecked():
                fmt = btn.property("fmt_id")
                break

        # Abort previous thread
        if self._thread and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1000)

        # Start generation
        self._worker = ReportGenerateWorker(self._db_manager, session_id, fmt)
        self._thread = QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_generate_finished)
        self._worker.error.connect(self._on_generate_error)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()

        self._generate_btn.setEnabled(False)
        self._generate_btn.setText("Generating…")
        self._status_lbl.setText("")

    def _on_generate_finished(self, path_str: str, fmt_label: str) -> None:
        self._generate_btn.setEnabled(True)
        self._generate_btn.setText("▶  Generate")
        if path_str:
            self._status_lbl.setText(f"✅  {fmt_label} saved.")
            QMessageBox.information(
                self, "Success",
                f"{fmt_label} generated successfully.\n\n{path_str}"
            )
            self._load_all_reports()
        else:
            self._status_lbl.setText("⚠  Generation produced no output.")

    def _on_generate_error(self, msg: str) -> None:
        self._generate_btn.setEnabled(True)
        self._generate_btn.setText("▶  Generate")
        self._status_lbl.setText("❌  Generation failed.")
        QMessageBox.critical(self, "Generation Failed", f"Error:\n{msg}")

    # ------------------------------------------------------------------
    # File management actions
    # ------------------------------------------------------------------

    def _on_open_file(self) -> None:
        """Open the selected report file with the system default application."""
        row = self._reports_table.currentRow()
        if row < 0 or row >= len(self._reports):
            QMessageBox.information(self, "No Selection", "Select a report row first.")
            return
        report = self._reports[row]
        file_path = report.get("file_path", "")
        if not file_path:
            QMessageBox.warning(self, "No Path", "No file path stored for this report.")
            return
        try:
            from src.reports import ReportManager
            manager = ReportManager(self._db_manager)
            success, msg = manager.open_report_file(file_path)
            if not success:
                QMessageBox.warning(self, "Cannot Open", msg)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _on_open_directory(self) -> None:
        """Open the reports/exports output directory in the file manager."""
        try:
            from src.reports import ReportManager
            manager = ReportManager(self._db_manager)
            success, msg = manager.open_output_directory()
            if not success:
                QMessageBox.warning(self, "Cannot Open Directory", msg)
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
