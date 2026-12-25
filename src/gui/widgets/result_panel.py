"""
result_panel.py
===============
Result display panel for detection and measurement results.
"""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QScrollArea, QFrame, QTableWidget, QTableWidgetItem,
    QHeaderView
)
from PySide6.QtCore import Qt
from typing import List, Dict, Any, Optional

from ..styles.colors import COLORS
from ..styles.theme import DIMENSIONS, SPACING, TYPOGRAPHY
from ..utils.ui_helpers import UIHelpers


class ResultPanel(QFrame):
    """Panel for displaying detection and measurement results in table format."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._setup_ui()
        self._apply_style()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(SPACING.PADDING_SMALL)
        layout.setContentsMargins(0, 0, 0, 0)

        # Header
        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(
            SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM,
            SPACING.PADDING_MEDIUM, SPACING.PADDING_SMALL
        )
        self._title_label = UIHelpers.create_label("Detection Results", "heading")
        header_layout.addWidget(self._title_label)
        self._count_label = UIHelpers.create_label("0 objects", "secondary")
        header_layout.addWidget(self._count_label)
        header_layout.addStretch()
        layout.addLayout(header_layout)

        # Results table — 4 columns that fit in the panel
        self._table = QTableWidget()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["ID", "Class", "Conf", "Size (px)"])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self._table.setColumnWidth(0, 28)   # ID
        self._table.verticalHeader().setVisible(False)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QTableWidget.SelectRows)
        self._table.setSelectionMode(QTableWidget.SingleSelection)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.setWordWrap(False)
        layout.addWidget(self._table)

        # Empty state
        self._empty_label = UIHelpers.create_label(
            "No detection results", "secondary", alignment=Qt.AlignCenter
        )
        self._empty_label.setVisible(False)
        layout.addWidget(self._empty_label)

    def _apply_style(self) -> None:
        self.setObjectName("resultPanel")
        self.setFrameShape(QFrame.StyledPanel)
        self._do_style()

    def _do_style(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        self.setStyleSheet(f"""
            QFrame#resultPanel {{
                background: {C.BACKGROUND_LIGHT};
                border: 1px solid {C.BORDER_SUBTLE};
                border-radius: {DIMENSIONS.RADIUS_LARGE}px;
            }}
        """)

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_style()

    def _create_cell(self, text: str) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignCenter)
        return item

    def _show_empty_state(self) -> None:
        self._table.setVisible(False)
        self._empty_label.setVisible(True)
        self._count_label.setText("0 objects")

    def _hide_empty_state(self) -> None:
        self._table.setVisible(True)
        self._empty_label.setVisible(False)

    def display_contour_results(self, results: List[Dict[str, Any]]) -> None:
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["ID", "Class", "Conf", "Size (px)"])
        self._table.setRowCount(0)
        if not results:
            self._show_empty_state()
            return
        self._hide_empty_state()
        self._count_label.setText(f"{len(results)} objects")
        for i, obj in enumerate(results):
            self._table.insertRow(i)
            bbox = obj.get("bbox", (0, 0, 0, 0))
            self._table.setItem(i, 0, self._create_cell(str(obj.get("object_id", i))))
            self._table.setItem(i, 1, self._create_cell("—"))
            self._table.setItem(i, 2, self._create_cell("—"))
            self._table.setItem(i, 3, self._create_cell(f"{bbox[2]}×{bbox[3]}"))

    def display_yolo_results(self, results: List[Dict[str, Any]]) -> None:
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["ID", "Class", "Conf", "Size (px)"])
        self._table.setRowCount(0)
        if not results:
            self._show_empty_state()
            return
        self._hide_empty_state()
        self._count_label.setText(f"{len(results)} objects")
        for i, obj in enumerate(results):
            self._table.insertRow(i)
            bbox = obj.get("bbox", (0, 0, 0, 0))
            conf = obj.get("confidence", 0.0)
            self._table.setItem(i, 0, self._create_cell(str(obj.get("object_id", i))))
            self._table.setItem(i, 1, self._create_cell(obj.get("class_name", "Unknown")))
            self._table.setItem(i, 2, self._create_cell(f"{conf:.2f}" if conf > 0 else "—"))
            self._table.setItem(i, 3, self._create_cell(f"{bbox[2]}×{bbox[3]}"))

    def display_measurement_results(self, results: List[Dict[str, Any]]) -> None:
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(["ID", "Width", "Height", "Status"])
        self._table.setRowCount(0)
        if not results:
            self._show_empty_state()
            return
        self._hide_empty_state()
        self._count_label.setText(f"{len(results)} measured")
        for i, obj in enumerate(results):
            self._table.insertRow(i)
            unit = obj.get("unit", "")
            w = obj.get("width")
            h = obj.get("height")
            self._table.setItem(i, 0, self._create_cell(str(obj.get("object_id", i))))
            self._table.setItem(i, 1, self._create_cell(f"{w:.2f} {unit}" if w else "—"))
            self._table.setItem(i, 2, self._create_cell(f"{h:.2f} {unit}" if h else "—"))
            self._table.setItem(i, 3, self._create_cell(obj.get("status", "—")))

    def clear(self) -> None:
        self._table.setRowCount(0)
        self._show_empty_state()

    def set_title(self, title: str) -> None:
        self._title_label.setText(title)
