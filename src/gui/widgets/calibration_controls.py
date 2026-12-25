"""
calibration_controls.py
========================
Right-panel controls widget for the Calibration workspace.

Responsibilities
-----------------
- Show method-specific input fields (scale vs perspective).
- Provide unit selection, reference dimension inputs, profile naming.
- Display step-by-step point-selection instructions.
- Show live pixel-distance readout as points are placed.
- Emit ``calibration_requested`` with a filled parameter dict when
  the user confirms inputs and presses Run Calibration.
- Emit ``save_requested`` with a profile name when Save Profile is
  clicked.
- Dynamically update when the point list changes.

The widget is intentionally free of engine calls; all calibration
computation is done in CalibrationWorker (task #6) and the page
coordinates both.
"""

from __future__ import annotations

import math
import logging
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QTextEdit, QVBoxLayout, QWidget,
)

from src.gui.styles.theme_helper import current_colors
from src.gui.styles.theme import SPACING
from src.gui.utils.ui_helpers import UIHelpers
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

UNITS = ["mm", "cm", "m", "in"]

SCALE_INSTRUCTIONS = [
    "Step 1 — Click Point 1 on the first end of your reference object.",
    "Step 2 — Click Point 2 on the second end of your reference object.",
    "Step 3 — Enter the actual length of the reference object below.",
    "Step 4 — Select the measurement unit.",
    "Step 5 — Click Run Calibration.",
]

PERSPECTIVE_INSTRUCTIONS = [
    "Step 1 — Click the Top-Left corner of your flat reference surface.",
    "Step 2 — Click the Top-Right corner.",
    "Step 3 — Click the Bottom-Right corner.",
    "Step 4 — Click the Bottom-Left corner.",
    "Step 5 — Enter the actual Width and Height of the surface.",
    "Step 6 — Select the measurement unit.",
    "Step 7 — Click Run Calibration.",
]


class CalibrationControlsWidget(QWidget):
    """
    Right panel: calibration method controls.

    Signals
    -------
    calibration_requested : dict
        Emitted when the user clicks Run Calibration.
        Keys for scale: ``known_length``, ``unit``, ``name``.
        Keys for perspective: ``ref_width``, ``ref_height``, ``unit``,
        ``name``, ``output_width``, ``output_height``.
    save_requested : str
        Emitted with the profile name string.
    clear_requested
        Emitted when the user clicks Reset Points.
    undo_requested
        Emitted when the user clicks Undo Last.
    """

    calibration_requested = Signal(dict)
    save_requested = Signal(str)
    clear_requested = Signal()
    undo_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._method: str = "scale"   # "scale" | "perspective"
        self._points: List[Tuple[float, float]] = []
        self._setup_ui()
        self._update_instructions()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        self.setMinimumWidth(270)
        self.setMaximumWidth(340)

        # Outer scroll area so the panel is usable at smaller heights
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        inner = QWidget()
        self._inner_layout = QVBoxLayout(inner)
        self._inner_layout.setSpacing(SPACING.SECTION_SPACING)
        self._inner_layout.setContentsMargins(
            SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM,
            SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM,
        )

        # Title
        title = UIHelpers.create_label("Calibration Controls", "heading")
        self._inner_layout.addWidget(title)

        # --- Instructions ---
        self._instruction_group = self._build_instruction_panel()
        self._inner_layout.addWidget(self._instruction_group)

        # --- Method-specific panels ---
        self._scale_panel = self._build_scale_panel()
        self._inner_layout.addWidget(self._scale_panel)

        self._perspective_panel = self._build_perspective_panel()
        self._inner_layout.addWidget(self._perspective_panel)

        # --- Point summary ---
        self._points_group = self._build_points_summary()
        self._inner_layout.addWidget(self._points_group)

        # --- Profile name ---
        self._name_group = self._build_name_panel()
        self._inner_layout.addWidget(self._name_group)

        # --- Run / clear ---
        self._inner_layout.addWidget(self._build_action_buttons())

        self._inner_layout.addStretch()

        scroll.setWidget(inner)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        self._do_style()
        self._switch_method_panels()

    def _do_style(self) -> None:
        C = current_colors()
        self.setStyleSheet(f"""
            QWidget {{
                background: {C.BACKGROUND_MEDIUM};
            }}
            QGroupBox {{
                font-weight: 600;
                font-size: 10pt;
                border: 1px solid {C.BORDER_SUBTLE};
                border-radius: 6px;
                margin-top: 6px;
                padding-top: 6px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 8px;
                color: {C.TEXT_SECONDARY};
            }}
            QLabel {{
                background: transparent;
            }}
            QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{
                background: {C.BACKGROUND_LIGHT};
                border: 1px solid {C.BORDER_MEDIUM};
                border-radius: 4px;
                padding: 4px 8px;
                color: {C.TEXT_PRIMARY};
                min-height: 26px;
            }}
            QLineEdit:focus, QDoubleSpinBox:focus,
            QSpinBox:focus, QComboBox:focus {{
                border-color: {C.ACCENT_PRIMARY};
            }}
        """)

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_style()

    # ------------------------------------------------------------------
    # Panel builders
    # ------------------------------------------------------------------

    def _build_instruction_panel(self) -> QGroupBox:
        group = QGroupBox("Instructions")
        layout = QVBoxLayout(group)
        layout.setSpacing(4)
        layout.setContentsMargins(8, 8, 8, 8)

        self._instruction_label = QLabel()
        self._instruction_label.setWordWrap(True)
        self._instruction_label.setObjectName("instructionLabel")
        C = current_colors()
        self._instruction_label.setStyleSheet(
            f"color: {C.INFO}; font-size: 9pt; background: transparent;"
        )
        layout.addWidget(self._instruction_label)
        return group

    def _build_scale_panel(self) -> QGroupBox:
        group = QGroupBox("Scale Calibration")
        form = QFormLayout(group)
        form.setSpacing(8)
        form.setContentsMargins(8, 10, 8, 8)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        # Pixel distance (read-only, computed from points)
        self._pixel_dist_label = QLabel("—")
        self._pixel_dist_label.setObjectName("pixelDistLabel")
        form.addRow("Pixel distance:", self._pixel_dist_label)

        # Reference length
        self._ref_length_spin = QDoubleSpinBox()
        self._ref_length_spin.setRange(0.001, 1_000_000.0)
        self._ref_length_spin.setDecimals(4)
        self._ref_length_spin.setValue(10.0)
        self._ref_length_spin.setSuffix("  (enter actual length)")
        form.addRow("Reference length:", self._ref_length_spin)

        # Unit
        self._scale_unit_combo = QComboBox()
        self._scale_unit_combo.addItems(UNITS)
        self._scale_unit_combo.setCurrentText("cm")
        form.addRow("Unit:", self._scale_unit_combo)

        return group

    def _build_perspective_panel(self) -> QGroupBox:
        group = QGroupBox("Perspective Calibration")
        form = QFormLayout(group)
        form.setSpacing(8)
        form.setContentsMargins(8, 10, 8, 8)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        # Reference surface real-world size
        self._ref_width_spin = QDoubleSpinBox()
        self._ref_width_spin.setRange(0.001, 1_000_000.0)
        self._ref_width_spin.setDecimals(4)
        self._ref_width_spin.setValue(30.0)
        form.addRow("Surface width:", self._ref_width_spin)

        self._ref_height_spin = QDoubleSpinBox()
        self._ref_height_spin.setRange(0.001, 1_000_000.0)
        self._ref_height_spin.setDecimals(4)
        self._ref_height_spin.setValue(21.0)
        form.addRow("Surface height:", self._ref_height_spin)

        # Unit
        self._persp_unit_combo = QComboBox()
        self._persp_unit_combo.addItems(UNITS)
        self._persp_unit_combo.setCurrentText("cm")
        form.addRow("Unit:", self._persp_unit_combo)

        # Output plane size (pixels)
        self._out_width_spin = QSpinBox()
        self._out_width_spin.setRange(100, 4096)
        self._out_width_spin.setValue(800)
        form.addRow("Output width (px):", self._out_width_spin)

        self._out_height_spin = QSpinBox()
        self._out_height_spin.setRange(100, 4096)
        self._out_height_spin.setValue(600)
        form.addRow("Output height (px):", self._out_height_spin)

        return group

    def _build_points_summary(self) -> QGroupBox:
        group = QGroupBox("Selected Points")
        layout = QVBoxLayout(group)
        layout.setSpacing(4)
        layout.setContentsMargins(8, 8, 8, 8)

        self._points_text = QTextEdit()
        self._points_text.setReadOnly(True)
        self._points_text.setMaximumHeight(90)
        self._points_text.setPlaceholderText("No points selected yet.")
        C = current_colors()
        self._points_text.setStyleSheet(
            f"background: {C.BACKGROUND_DARK}; "
            f"color: {C.TEXT_SECONDARY}; "
            f"border: 1px solid {C.BORDER_SUBTLE}; "
            f"font-family: Consolas, monospace; font-size: 9pt;"
        )
        layout.addWidget(self._points_text)

        # Undo / Clear buttons
        btn_row = QHBoxLayout()
        self._undo_btn = UIHelpers.create_button("↩  Undo Last")
        self._undo_btn.setEnabled(False)
        self._undo_btn.clicked.connect(self.undo_requested.emit)
        btn_row.addWidget(self._undo_btn)

        self._clear_pts_btn = UIHelpers.create_button("✕  Clear All")
        self._clear_pts_btn.setEnabled(False)
        self._clear_pts_btn.clicked.connect(self.clear_requested.emit)
        btn_row.addWidget(self._clear_pts_btn)
        layout.addLayout(btn_row)

        return group

    def _build_name_panel(self) -> QGroupBox:
        group = QGroupBox("Profile Name")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)

        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("my_calibration (optional)")
        self._name_edit.setMaxLength(80)
        layout.addWidget(self._name_edit)
        return group

    def _build_action_buttons(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(6)
        layout.setContentsMargins(0, 0, 0, 0)

        self._run_btn = UIHelpers.create_button(
            "▶  Run Calibration", "primary"
        )
        self._run_btn.setEnabled(False)
        self._run_btn.setMinimumHeight(36)
        self._run_btn.clicked.connect(self._on_run_clicked)
        layout.addWidget(self._run_btn)

        self._save_btn = UIHelpers.create_button(
            "💾  Save Profile", "success"
        )
        self._save_btn.setEnabled(False)
        self._save_btn.setMinimumHeight(36)
        self._save_btn.clicked.connect(self._on_save_clicked)
        layout.addWidget(self._save_btn)

        return container

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_method(self, method: str) -> None:
        """Switch between ``"scale"`` and ``"perspective"`` panels."""
        if method not in ("scale", "perspective"):
            return
        self._method = method
        self._switch_method_panels()
        self._update_instructions()
        self._update_run_button_state()

    def on_points_changed(self, points: List[Tuple[float, float]]) -> None:
        """Called by the page whenever the point list changes."""
        self._points = list(points)
        self._update_points_display()
        self._update_pixel_distance()
        self._update_instructions()
        self._update_run_button_state()

        has_pts = len(points) > 0
        self._undo_btn.setEnabled(has_pts)
        self._clear_pts_btn.setEnabled(has_pts)

    def enable_save(self, enabled: bool) -> None:
        """Allow / forbid the Save Profile button."""
        self._save_btn.setEnabled(enabled)

    def get_profile_name(self) -> str:
        return self._name_edit.text().strip()

    def get_scale_params(self) -> Dict:
        return {
            "known_length": self._ref_length_spin.value(),
            "unit": self._scale_unit_combo.currentText(),
            "name": self.get_profile_name() or None,
        }

    def get_perspective_params(self) -> Dict:
        return {
            "ref_width": self._ref_width_spin.value(),
            "ref_height": self._ref_height_spin.value(),
            "unit": self._persp_unit_combo.currentText(),
            "output_width": self._out_width_spin.value(),
            "output_height": self._out_height_spin.value(),
            "name": self.get_profile_name() or None,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _switch_method_panels(self) -> None:
        self._scale_panel.setVisible(self._method == "scale")
        self._perspective_panel.setVisible(self._method == "perspective")

    def _update_instructions(self) -> None:
        """Update the instruction text based on current state."""
        instructions = (
            SCALE_INSTRUCTIONS if self._method == "scale"
            else PERSPECTIVE_INSTRUCTIONS
        )
        n = len(self._points)
        # Highlight the current step
        lines = []
        for i, text in enumerate(instructions):
            # Steps are numbered from 1; first n steps are done
            step_num = i  # step i requires i points placed already
            done = n > step_num if self._method == "scale" else (
                n > i if i < 4 else n >= 4
            )
            if done:
                lines.append(f"<s style='color:#666'>{text}</s>")
            elif n == step_num or (self._method == "perspective" and
                                   i == n and n < 4):
                C = current_colors()
                lines.append(
                    f"<b style='color:{C.WARNING}'>{text}</b>"
                )
            else:
                lines.append(f"<span style='color:#888'>{text}</span>")

        self._instruction_label.setText(
            "<br>".join(lines)
        )

    def _update_points_display(self) -> None:
        if not self._points:
            self._points_text.setPlainText("")
            self._points_text.setPlaceholderText("No points selected yet.")
            return
        lines = [
            f"P{i+1}: ({p[0]:.1f}, {p[1]:.1f})"
            for i, p in enumerate(self._points)
        ]
        self._points_text.setPlainText("\n".join(lines))

    def _update_pixel_distance(self) -> None:
        """Update the pixel-distance readout for scale mode."""
        if self._method != "scale":
            return
        if len(self._points) >= 2:
            dx = self._points[1][0] - self._points[0][0]
            dy = self._points[1][1] - self._points[0][1]
            dist = math.hypot(dx, dy)
            self._pixel_dist_label.setText(f"{dist:.2f} px")
        else:
            self._pixel_dist_label.setText("—")

    def _update_run_button_state(self) -> None:
        """Enable Run only when enough points are placed."""
        required = 2 if self._method == "scale" else 4
        can_run = len(self._points) >= required
        self._run_btn.setEnabled(can_run)

    def _on_run_clicked(self) -> None:
        params: Dict = {"method": self._method}
        if self._method == "scale":
            params.update(self.get_scale_params())
        else:
            params.update(self.get_perspective_params())
        self.calibration_requested.emit(params)

    def _on_save_clicked(self) -> None:
        name = self.get_profile_name()
        self.save_requested.emit(name)
