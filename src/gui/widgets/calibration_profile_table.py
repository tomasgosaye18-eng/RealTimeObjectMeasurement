"""
calibration_profile_table.py
=============================
Bottom-panel profile management table for the Calibration workspace.

Responsibilities
-----------------
- Load and display saved calibration profiles from the manager.
- Show columns: Profile Name | Method | Unit | Scale/Info | Status |
  Created | Active.
- Provide Activate, View Details, Rename, Delete, and Refresh actions.
- Emit ``profile_activated``, ``profile_deleted``, ``profile_renamed``
  signals so the page can call the manager.
- Highlight the currently active profile row.
- Display profile count in the group-box title.

The table reads profile data through the CalibrationManager but never
calls the engine directly — all state changes are delegated to the
page via signals.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSizePolicy, QTableWidget,
    QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget,
)

from src.calibration.calibration_profile import CalibrationProfile, CalibrationStatus
from src.gui.styles.theme_helper import current_colors
from src.gui.styles.theme import SPACING
from src.gui.utils.ui_helpers import UIHelpers
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Column indices
COL_NAME = 0
COL_METHOD = 1
COL_UNIT = 2
COL_INFO = 3
COL_STATUS = 4
COL_CREATED = 5
COL_ACTIVE = 6
NUM_COLS = 7
HEADERS = ["Profile Name", "Method", "Unit", "Scale / Info",
           "Status", "Created", "Active"]


class CalibrationProfileTable(QWidget):
    """
    Profile management panel with a sortable table and action buttons.

    Signals
    -------
    profile_activated : str
        profile_id of the profile to activate.
    profile_deleted : str
        profile_id of the profile to delete.
    profile_renamed : tuple[str, str]
        (profile_id, new_name).
    refresh_requested
        Emitted when the user clicks Refresh.
    profile_selected : str
        profile_id of the currently selected row.
    """

    profile_activated = Signal(str)
    profile_deleted = Signal(str)
    profile_renamed = Signal(tuple)
    refresh_requested = Signal()
    profile_selected = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._profiles: Dict[str, CalibrationProfile] = {}  # id -> profile
        self._active_id: Optional[str] = None
        self._setup_ui()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(SPACING.PADDING_SMALL)
        layout.setContentsMargins(0, 0, 0, 0)

        # Title row
        title_row = QHBoxLayout()
        self._title_label = UIHelpers.create_label(
            "Calibration Profiles", "heading"
        )
        title_row.addWidget(self._title_label)
        title_row.addStretch()

        self._refresh_btn = UIHelpers.create_button("↻  Refresh")
        self._refresh_btn.setFixedHeight(28)
        self._refresh_btn.clicked.connect(self.refresh_requested.emit)
        title_row.addWidget(self._refresh_btn)
        layout.addLayout(title_row)

        # Table
        self._table = QTableWidget(0, NUM_COLS)
        self._table.setHorizontalHeaderLabels(HEADERS)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setAlternatingRowColors(True)
        self._table.verticalHeader().setVisible(False)
        self._table.setMinimumHeight(160)
        self._table.setMaximumHeight(240)

        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(COL_NAME, QHeaderView.Stretch)
        hdr.setSectionResizeMode(COL_METHOD, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_UNIT, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_INFO, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_STATUS, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_CREATED, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_ACTIVE, QHeaderView.ResizeToContents)

        self._table.selectionModel().selectionChanged.connect(
            self._on_selection_changed
        )
        layout.addWidget(self._table)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        self._activate_btn = UIHelpers.create_button(
            "✓  Activate", "success"
        )
        self._activate_btn.setEnabled(False)
        self._activate_btn.setFixedHeight(30)
        self._activate_btn.clicked.connect(self._on_activate)
        btn_row.addWidget(self._activate_btn)

        self._view_btn = UIHelpers.create_button("🔍  View Details")
        self._view_btn.setEnabled(False)
        self._view_btn.setFixedHeight(30)
        self._view_btn.clicked.connect(self._on_view)
        btn_row.addWidget(self._view_btn)

        self._rename_btn = UIHelpers.create_button("✏  Rename")
        self._rename_btn.setEnabled(False)
        self._rename_btn.setFixedHeight(30)
        self._rename_btn.clicked.connect(self._on_rename)
        btn_row.addWidget(self._rename_btn)

        self._delete_btn = UIHelpers.create_button("🗑  Delete", "danger")
        self._delete_btn.setEnabled(False)
        self._delete_btn.setFixedHeight(30)
        self._delete_btn.clicked.connect(self._on_delete)
        btn_row.addWidget(self._delete_btn)

        btn_row.addStretch()
        layout.addLayout(btn_row)

        self._do_style()

    def _do_style(self) -> None:
        C = current_colors()
        self._table.setStyleSheet(f"""
            QTableWidget {{
                background: {C.BACKGROUND_MEDIUM};
                alternate-background-color: {C.BACKGROUND_LIGHT};
                color: {C.TEXT_PRIMARY};
                gridline-color: {C.BORDER_SUBTLE};
                border: 1px solid {C.BORDER_SUBTLE};
                border-radius: 4px;
                selection-background-color: {C.ACCENT_PRIMARY};
                selection-color: {C.TEXT_INVERTED};
            }}
            QHeaderView::section {{
                background: {C.BACKGROUND_LIGHT};
                color: {C.TEXT_SECONDARY};
                padding: 4px 8px;
                border: none;
                border-bottom: 1px solid {C.BORDER_MEDIUM};
                font-weight: 600;
                font-size: 9pt;
            }}
            QTableWidget::item {{
                padding: 4px 6px;
            }}
        """)

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_style()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def populate(
        self,
        profiles: Dict[str, CalibrationProfile],
        active_id: Optional[str] = None,
    ) -> None:
        """
        Rebuild the table from a dict of loaded CalibrationProfile objects.

        Parameters
        ----------
        profiles : dict
            Mapping of ``profile_id -> CalibrationProfile``.
        active_id : str, optional
            ID of the currently active profile (highlighted in table).
        """
        self._profiles = profiles
        self._active_id = active_id

        self._table.setRowCount(0)
        C = current_colors()

        for pid, profile in sorted(
            profiles.items(),
            key=lambda kv: kv[1].created_at,
            reverse=True,
        ):
            row = self._table.rowCount()
            self._table.insertRow(row)

            # Name
            name_item = QTableWidgetItem(profile.name)
            name_item.setData(Qt.UserRole, pid)  # store id for retrieval
            self._table.setItem(row, COL_NAME, name_item)

            # Method
            self._table.setItem(
                row, COL_METHOD,
                QTableWidgetItem(profile.method.value.capitalize()),
            )

            # Unit
            self._table.setItem(
                row, COL_UNIT, QTableWidgetItem(profile.unit)
            )

            # Scale / info
            if profile.is_scale and profile.pixels_per_unit is not None:
                info = f"{profile.pixels_per_unit:.4f} px/{profile.unit}"
            elif profile.is_perspective and profile.plane_size:
                info = f"{profile.plane_size[0]}×{profile.plane_size[1]} px"
            else:
                info = "—"
            self._table.setItem(row, COL_INFO, QTableWidgetItem(info))

            # Status — coloured
            status_item = QTableWidgetItem(profile.status.value.upper())
            status_color = {
                "valid": C.SUCCESS,
                "active": C.ACCENT_PRIMARY,
                "invalid": C.ERROR,
                "pending": C.WARNING,
            }.get(profile.status.value, C.TEXT_SECONDARY)
            status_item.setForeground(
                self._table.palette().color(
                    self._table.foregroundRole()
                )
            )
            status_item.setData(Qt.ForegroundRole, _color_from_hex(status_color))
            self._table.setItem(row, COL_STATUS, status_item)

            # Created
            try:
                dt = datetime.fromisoformat(profile.created_at)
                created_str = dt.strftime("%Y-%m-%d %H:%M")
            except Exception:
                created_str = profile.created_at[:16] if profile.created_at else "—"
            self._table.setItem(row, COL_CREATED, QTableWidgetItem(created_str))

            # Active marker
            is_active = pid == active_id
            active_item = QTableWidgetItem("★" if is_active else "")
            active_item.setTextAlignment(Qt.AlignCenter)
            if is_active:
                active_item.setData(
                    Qt.ForegroundRole, _color_from_hex(C.ACCENT_PRIMARY)
                )
            self._table.setItem(row, COL_ACTIVE, active_item)

            # Highlight active row
            if is_active:
                for col in range(NUM_COLS):
                    item = self._table.item(row, col)
                    if item:
                        item.setBackground(_color_from_hex(C.BACKGROUND_HOVER))

        self._title_label.setText(
            f"Calibration Profiles ({len(profiles)})"
        )
        self._update_button_states()

    def set_active_id(self, profile_id: Optional[str]) -> None:
        """Update the active-profile highlight without a full repopulate."""
        self._active_id = profile_id
        self.populate(self._profiles, active_id=profile_id)

    def get_selected_profile_id(self) -> Optional[str]:
        """Return the profile_id of the currently selected row, or None."""
        rows = self._table.selectedItems()
        if not rows:
            return None
        row = self._table.currentRow()
        item = self._table.item(row, COL_NAME)
        if item is None:
            return None
        return item.data(Qt.UserRole)

    def get_selected_profile(self) -> Optional[CalibrationProfile]:
        pid = self.get_selected_profile_id()
        if pid is None:
            return None
        return self._profiles.get(pid)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_selection_changed(self) -> None:
        self._update_button_states()
        pid = self.get_selected_profile_id()
        if pid:
            self.profile_selected.emit(pid)

    def _update_button_states(self) -> None:
        pid = self.get_selected_profile_id()
        has_selection = pid is not None
        is_active = pid == self._active_id

        self._activate_btn.setEnabled(has_selection and not is_active)
        self._view_btn.setEnabled(has_selection)
        self._rename_btn.setEnabled(has_selection)
        self._delete_btn.setEnabled(has_selection)

    def _on_activate(self) -> None:
        pid = self.get_selected_profile_id()
        if pid:
            self.profile_activated.emit(pid)

    def _on_view(self) -> None:
        profile = self.get_selected_profile()
        if profile is None:
            return
        dlg = _ProfileDetailDialog(profile, self)
        dlg.exec()

    def _on_rename(self) -> None:
        pid = self.get_selected_profile_id()
        profile = self.get_selected_profile()
        if pid is None or profile is None:
            return

        dlg = _RenameDialog(profile.name, self)
        if dlg.exec() == QDialog.Accepted:
            new_name = dlg.get_name()
            if new_name and new_name != profile.name:
                self.profile_renamed.emit((pid, new_name))

    def _on_delete(self) -> None:
        pid = self.get_selected_profile_id()
        profile = self.get_selected_profile()
        if pid is None or profile is None:
            return

        answer = QMessageBox.question(
            self,
            "Delete Profile",
            f"Delete profile «{profile.name}»?\n\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.profile_deleted.emit(pid)


# ---------------------------------------------------------------------------
# Helper: hex -> QColor
# ---------------------------------------------------------------------------

def _color_from_hex(hex_str: str):
    from PySide6.QtGui import QColor
    return QColor(hex_str)


# ---------------------------------------------------------------------------
# Detail dialog
# ---------------------------------------------------------------------------

class _ProfileDetailDialog(QDialog):
    """Read-only dialog showing all fields of a CalibrationProfile."""

    def __init__(
        self, profile: CalibrationProfile, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Profile Details — {profile.name}")
        self.setMinimumWidth(480)
        self.setMinimumHeight(320)

        layout = QVBoxLayout(self)

        text = QTextEdit()
        text.setReadOnly(True)
        text.setPlainText(self._format(profile))
        C = current_colors()
        text.setStyleSheet(
            f"background: {C.BACKGROUND_DARK}; color: {C.TEXT_PRIMARY}; "
            f"font-family: Consolas, monospace; font-size: 9pt;"
        )
        layout.addWidget(text)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _format(p: CalibrationProfile) -> str:
        lines = [
            f"Profile ID  : {p.profile_id}",
            f"Name        : {p.name}",
            f"Method      : {p.method.value}",
            f"Unit        : {p.unit}",
            f"Status      : {p.status.value}",
            f"Created     : {p.created_at}",
            "",
        ]
        if p.is_scale:
            lines += [
                "── Scale Calibration ──────────────────────",
                f"Reference length  : {p.reference_length} {p.unit}",
                f"Reference pixels  : {p.reference_pixel_length} px",
                f"Pixels per unit   : {p.pixels_per_unit} px/{p.unit}",
            ]
        else:
            lines += [
                "── Perspective Calibration ─────────────────",
                f"Plane size        : {p.plane_size}",
                f"Source image size : {p.source_image_size}",
                f"Has homography    : {p.homography is not None}",
            ]

        if p.validation.errors:
            lines.append("")
            lines.append("── Validation Errors ──────────────────────")
            lines.extend(f"  • {e}" for e in p.validation.errors)

        if p.validation.warnings:
            lines.append("")
            lines.append("── Validation Warnings ────────────────────")
            lines.extend(f"  • {w}" for w in p.validation.warnings)

        if p.validation.metrics:
            lines.append("")
            lines.append("── Metrics ────────────────────────────────")
            for k, v in p.validation.metrics.items():
                lines.append(f"  {k}: {v}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Rename dialog
# ---------------------------------------------------------------------------

class _RenameDialog(QDialog):
    def __init__(
        self, current_name: str, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Rename Profile")
        self.setMinimumWidth(320)

        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("New profile name:"))
        self._edit = QLineEdit(current_name)
        self._edit.setMaxLength(80)
        self._edit.selectAll()
        layout.addWidget(self._edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_name(self) -> str:
        return self._edit.text().strip()
