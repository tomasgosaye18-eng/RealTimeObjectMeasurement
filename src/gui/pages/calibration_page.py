"""
calibration_page.py
===================
Camera Calibration workspace — Scale calibration GUI.

Workflow:
1. User opens an image (or captures from camera).
2. User clicks two points on the reference object edge.
3. User types the real-world length of that edge (cm/mm/m/in).
4. Click "Calibrate" → pixels_per_unit computed and profile saved.
5. Existing profiles can be loaded / deleted.
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPoint, Signal
from PySide6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QMouseEvent
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QFileDialog, QComboBox,
    QDoubleSpinBox, QLineEdit, QListWidget, QListWidgetItem,
    QSplitter, QMessageBox, QScrollArea,
)

from ..utils.ui_helpers import UIHelpers
from ..widgets.notification_widget import NotificationWidget

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Interactive image widget for two-point line measurement
# ---------------------------------------------------------------------------

class ClickableImageLabel(QLabel):
    """QLabel that lets the user click two points and reports pixel distance."""

    points_updated = Signal(float)   # emits pixel distance when both set

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.CrossCursor)
        self.setMinimumSize(400, 300)
        self._pts: list = []          # up to 2 QPoint (in label coords)
        self._scale_x = 1.0           # label→image coord scale
        self._scale_y = 1.0
        self._offset_x = 0
        self._offset_y = 0
        self._pixmap_base: Optional[QPixmap] = None

    def set_image(self, bgr: np.ndarray) -> None:
        """Display a BGR numpy image and reset any drawn points."""
        self._pts.clear()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self._pixmap_base = QPixmap.fromImage(qimg)
        self._refresh()

    def clear_points(self) -> None:
        self._pts.clear()
        self._refresh()

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if self._pixmap_base is None:
            return
        if ev.button() != Qt.LeftButton:
            return
        if len(self._pts) >= 2:
            self._pts.clear()
        self._pts.append(ev.position().toPoint())
        self._refresh()
        if len(self._pts) == 2:
            d = self._pixel_distance()
            self.points_updated.emit(d)

    def _pixel_distance(self) -> float:
        if len(self._pts) < 2:
            return 0.0
        p1 = self._to_image_coords(self._pts[0])
        p2 = self._to_image_coords(self._pts[1])
        return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))

    def _to_image_coords(self, label_pt: QPoint):
        """Convert label-space point to original image-space point."""
        pm = self.pixmap()
        if pm is None:
            return (label_pt.x(), label_pt.y())
        lw, lh = self.width(), self.height()
        pw, ph = pm.width(), pm.height()
        # Scaled pixmap is centered inside the label
        ox = (lw - pw) // 2
        oy = (lh - ph) // 2
        if self._pixmap_base:
            orig_w = self._pixmap_base.width()
            orig_h = self._pixmap_base.height()
            sx = orig_w / pw if pw else 1.0
            sy = orig_h / ph if ph else 1.0
            x = int((label_pt.x() - ox) * sx)
            y = int((label_pt.y() - oy) * sy)
            return (x, y)
        return (label_pt.x(), label_pt.y())

    def _refresh(self) -> None:
        if self._pixmap_base is None:
            return
        pm = self._pixmap_base.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        if self._pts:
            painter = QPainter(pm)
            lw, lh = self.width(), self.height()
            pw, ph = pm.width(), pm.height()
            ox = (lw - pw) // 2
            oy = (lh - ph) // 2
            orig_w = self._pixmap_base.width()
            orig_h = self._pixmap_base.height()
            sx = pw / orig_w if orig_w else 1.0
            sy = ph / orig_h if orig_h else 1.0

            def to_pm(qp: QPoint):
                x = int((qp.x() - ox) * sx) if pm else qp.x()
                y = int((qp.y() - oy) * sy) if pm else qp.y()
                return QPoint(x, y)

            pen = QPen(QColor(0, 255, 0), 3)
            painter.setPen(pen)
            pts_pm = [to_pm(p) for p in self._pts]
            for p in pts_pm:
                painter.drawEllipse(p, 6, 6)
            if len(pts_pm) == 2:
                painter.drawLine(pts_pm[0], pts_pm[1])
                mid = QPoint(
                    (pts_pm[0].x() + pts_pm[1].x()) // 2,
                    (pts_pm[0].y() + pts_pm[1].y()) // 2 - 10,
                )
                d = self._pixel_distance()
                painter.setPen(QPen(QColor(255, 255, 0), 2))
                painter.drawText(mid, f"{d:.1f} px")
            painter.end()
        self.setPixmap(pm)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._refresh()


# ---------------------------------------------------------------------------
# Calibration Page
# ---------------------------------------------------------------------------

class CalibrationPage(QWidget):
    """Scale calibration workspace."""

    def __init__(self, app_controller, parent=None):
        super().__init__(parent)
        self._controller = app_controller
        self._current_image: Optional[np.ndarray] = None
        self._pixel_length: float = 0.0
        self._setup_ui()
        self._refresh_profiles()
        self._update_status_banner()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_left_panel())
        root.addWidget(self._build_center_panel(), 1)

    # ---- left panel ---------------------------------------------------

    def _build_left_panel(self) -> QWidget:
        # Outer container — fixed width, holds the scroll area
        outer = QWidget()
        outer.setFixedWidth(320)
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(0, 0, 0, 0)
        outer_lay.setSpacing(0)

        # Scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(scroll.Shape.NoFrame)

        # Inner widget inside scroll
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(14, 16, 14, 16)
        lay.setSpacing(10)

        lay.addWidget(UIHelpers.create_label("Calibration", "title"))

        # -- Step 1: image source --
        src_grp = QGroupBox("Step 1 — Load Image")
        src_lay = QVBoxLayout(src_grp)
        src_lay.setContentsMargins(10, 12, 10, 10)
        src_lay.setSpacing(6)

        self._open_btn = UIHelpers.create_button("📂  Open Image", "primary")
        self._open_btn.setMinimumHeight(36)
        self._open_btn.clicked.connect(self._open_image)
        src_lay.addWidget(self._open_btn)

        self._clear_pts_btn = UIHelpers.create_button("✕  Clear Points")
        self._clear_pts_btn.setMinimumHeight(32)
        self._clear_pts_btn.clicked.connect(self._clear_points)
        src_lay.addWidget(self._clear_pts_btn)

        self._pixel_lbl = UIHelpers.create_label("Pixel distance: —", "secondary")
        src_lay.addWidget(self._pixel_lbl)

        self._hint_lbl = UIHelpers.create_label(
            "💡 Click two points on the reference object edge",
            "secondary"
        )
        self._hint_lbl.setWordWrap(True)
        src_lay.addWidget(self._hint_lbl)

        lay.addWidget(src_grp)

        # -- Step 2: reference object size --
        ref_grp = QGroupBox("Step 2 — Reference Object")
        ref_lay = QVBoxLayout(ref_grp)
        ref_lay.setContentsMargins(10, 12, 10, 10)
        ref_lay.setSpacing(8)

        # real-world length
        row1 = QHBoxLayout()
        lbl1 = UIHelpers.create_label("Real length:")
        lbl1.setMinimumWidth(80)
        lbl1.setMaximumWidth(80)
        row1.addWidget(lbl1)
        self._length_spin = QDoubleSpinBox()
        self._length_spin.setRange(0.1, 10000.0)
        self._length_spin.setSingleStep(1.0)
        self._length_spin.setValue(10.0)
        self._length_spin.setMinimumHeight(30)
        row1.addWidget(self._length_spin, 1)
        ref_lay.addLayout(row1)

        # unit
        row2 = QHBoxLayout()
        lbl2 = UIHelpers.create_label("Unit:")
        lbl2.setMinimumWidth(80)
        lbl2.setMaximumWidth(80)
        row2.addWidget(lbl2)
        self._unit_combo = QComboBox()
        self._unit_combo.addItems(["cm", "mm", "m", "in"])
        self._unit_combo.setMinimumHeight(30)
        row2.addWidget(self._unit_combo, 1)
        ref_lay.addLayout(row2)

        # optional name
        row3 = QHBoxLayout()
        lbl3 = UIHelpers.create_label("Name:")
        lbl3.setMinimumWidth(80)
        lbl3.setMaximumWidth(80)
        row3.addWidget(lbl3)
        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("e.g. coin-10cm")
        self._name_edit.setMinimumHeight(30)
        row3.addWidget(self._name_edit, 1)
        ref_lay.addLayout(row3)

        lay.addWidget(ref_grp)

        # -- Step 3: calibrate (side by side) --
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._calibrate_btn = UIHelpers.create_button("⚙  Calibrate & Save", "primary")
        self._calibrate_btn.setMinimumHeight(40)
        self._calibrate_btn.clicked.connect(self._run_calibration)
        btn_row.addWidget(self._calibrate_btn)

        self._clear_btn = UIHelpers.create_button("🗑  Clear", "danger")
        self._clear_btn.setMinimumHeight(40)
        self._clear_btn.setMaximumWidth(100)
        self._clear_btn.clicked.connect(self._clear_calibration)
        btn_row.addWidget(self._clear_btn)
        lay.addLayout(btn_row)

        # -- Saved profiles --
        prof_grp = QGroupBox("Saved Profiles")
        prof_lay = QVBoxLayout(prof_grp)
        prof_lay.setContentsMargins(8, 8, 8, 8)
        prof_lay.setSpacing(6)

        self._profile_list = QListWidget()
        self._profile_list.setMinimumHeight(100)
        self._profile_list.setMaximumHeight(140)
        self._profile_list.itemDoubleClicked.connect(self._load_profile)
        prof_lay.addWidget(self._profile_list)

        btn_row = QHBoxLayout()
        self._load_btn = UIHelpers.create_button("✔  Load", "primary")
        self._load_btn.setMinimumHeight(32)
        self._load_btn.clicked.connect(
            lambda: self._load_profile(self._profile_list.currentItem())
        )
        btn_row.addWidget(self._load_btn)
        self._delete_btn = UIHelpers.create_button("🗑  Delete", "danger")
        self._delete_btn.setMinimumHeight(32)
        self._delete_btn.clicked.connect(self._delete_profile)
        btn_row.addWidget(self._delete_btn)
        prof_lay.addLayout(btn_row)
        lay.addWidget(prof_grp)

        lay.addStretch()

        scroll.setWidget(inner)
        outer_lay.addWidget(scroll)
        return outer

    # ---- center panel -------------------------------------------------

    def _build_center_panel(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        self._notification = NotificationWidget()
        lay.addWidget(self._notification)

        # Status banner
        self._status_lbl = QLabel("No calibration active")
        self._status_lbl.setAlignment(Qt.AlignCenter)
        self._status_lbl.setStyleSheet(
            "font-size: 13px; font-weight: bold; padding: 6px; "
            "border-radius: 6px; background: #555;"
        )
        lay.addWidget(self._status_lbl)

        # Image viewer
        img_grp = QGroupBox("Image — click two points to measure reference edge")
        img_lay = QVBoxLayout(img_grp)
        img_lay.setContentsMargins(6, 6, 6, 6)
        self._image_lbl = ClickableImageLabel()
        self._image_lbl.points_updated.connect(self._on_points_updated)
        img_lay.addWidget(self._image_lbl)
        lay.addWidget(img_grp, 1)

        # Result info
        self._result_lbl = UIHelpers.create_label(
            "Open an image, click two points on the reference object, then calibrate.",
            "secondary"
        )
        self._result_lbl.setWordWrap(True)
        self._result_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self._result_lbl)

        return panel

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "",
            "Images (*.jpg *.jpeg *.png *.bmp *.tiff)"
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            self._notification.show_error("Could not load image.")
            return
        self._current_image = img
        self._image_lbl.set_image(img)
        self._pixel_length = 0.0
        self._pixel_lbl.setText("Pixel distance: — (click two points)")
        self._notification.show_info(f"Loaded: {Path(path).name}")

    def _on_points_updated(self, px_dist: float) -> None:
        self._pixel_length = px_dist
        self._pixel_lbl.setText(f"Pixel distance: {px_dist:.1f} px")
        self._notification.show_success(
            f"Measured {px_dist:.1f} px — now enter real length and click Calibrate."
        )

    def _clear_points(self) -> None:
        self._image_lbl.clear_points()
        self._pixel_length = 0.0
        self._pixel_lbl.setText("Pixel distance: —")

    def _run_calibration(self) -> None:
        if self._pixel_length <= 0:
            self._notification.show_error(
                "No pixel measurement — click two points on the image first."
            )
            return
        known = self._length_spin.value()
        unit = self._unit_combo.currentText()
        name = self._name_edit.text().strip() or None
        src_size = None
        if self._current_image is not None:
            h, w = self._current_image.shape[:2]
            src_size = (w, h)

        try:
            engine = self._controller.get_calibration_engine()
            profile = engine.calibrate_scale(
                known_length=known,
                pixel_length=self._pixel_length,
                unit=unit,
                name=name,
                source_image_size=src_size,
            )
            engine.manager.save(profile)
            self._controller.set_active_calibration(profile)

            ppu = profile.pixels_per_unit or 0.0
            self._result_lbl.setText(
                f"✅  Calibrated!   {ppu:.2f} px/{unit}   "
                f"(reference: {known} {unit} = {self._pixel_length:.1f} px)"
            )
            self._notification.show_success(
                f"Calibration saved — {ppu:.2f} px/{unit}"
            )
            self._refresh_profiles()
            self._update_status_banner()

        except Exception as exc:
            logger.exception("Calibration failed")
            self._notification.show_error(f"Calibration failed: {exc}")

    def _clear_calibration(self) -> None:
        self._controller.clear_calibration()
        self._update_status_banner()
        self._result_lbl.setText("Calibration cleared.")
        self._notification.show_info("Calibration cleared.")

    # -- profile list --

    def _refresh_profiles(self) -> None:
        self._profile_list.clear()
        try:
            summaries = self._controller.get_calibration_profiles()
            for pid, summary in sorted(summaries.items(), reverse=True):
                item = QListWidgetItem(summary)
                item.setData(Qt.UserRole, pid)
                self._profile_list.addItem(item)
        except Exception as exc:
            logger.warning("Could not list profiles: %s", exc)

    def _load_profile(self, item: Optional[QListWidgetItem]) -> None:
        if item is None:
            return
        pid = item.data(Qt.UserRole)
        try:
            engine = self._controller.get_calibration_engine()
            profile = engine.manager.load(pid)
            self._controller.set_active_calibration(profile)
            self._update_status_banner()
            self._notification.show_success(f"Profile loaded: {pid[:24]}…")
        except Exception as exc:
            self._notification.show_error(f"Load failed: {exc}")

    def _delete_profile(self) -> None:
        item = self._profile_list.currentItem()
        if item is None:
            return
        pid = item.data(Qt.UserRole)
        reply = QMessageBox.question(
            self, "Delete Profile",
            f"Delete profile {pid}?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        try:
            engine = self._controller.get_calibration_engine()
            engine.manager.delete(pid)
            self._refresh_profiles()
            self._update_status_banner()
            self._notification.show_info("Profile deleted.")
        except Exception as exc:
            self._notification.show_error(f"Delete failed: {exc}")

    def _update_status_banner(self) -> None:
        if self._controller.is_calibrated():
            profile = self._controller.get_active_profile()
            if profile and profile.pixels_per_unit:
                txt = (
                    f"✅  Active calibration: {profile.pixels_per_unit:.2f} px/{profile.unit}"
                    f"   —   {profile.name}"
                )
                self._status_lbl.setStyleSheet(
                    "font-size:13px; font-weight:bold; padding:6px; "
                    "border-radius:6px; background:#1a6b2f; color:#fff;"
                )
            else:
                txt = "✅  Calibration active"
                self._status_lbl.setStyleSheet(
                    "font-size:13px; font-weight:bold; padding:6px; "
                    "border-radius:6px; background:#1a6b2f; color:#fff;"
                )
        else:
            txt = "⚠  No calibration active — measurements will be in pixels"
            self._status_lbl.setStyleSheet(
                "font-size:13px; font-weight:bold; padding:6px; "
                "border-radius:6px; background:#7a4000; color:#fff;"
            )
        self._status_lbl.setText(txt)

    # ------------------------------------------------------------------
    # Controller signal
    # ------------------------------------------------------------------

    def showEvent(self, ev):
        super().showEvent(ev)
        self._refresh_profiles()
        self._update_status_banner()
        try:
            self._controller.calibration_changed.connect(
                self._on_calibration_changed
            )
        except Exception:
            pass

    def hideEvent(self, ev):
        super().hideEvent(ev)
        try:
            self._controller.calibration_changed.disconnect(
                self._on_calibration_changed
            )
        except Exception:
            pass

    def _on_calibration_changed(self, profile) -> None:
        self._update_status_banner()
