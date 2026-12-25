"""
calibration_result_panel.py
============================
Right-side result display panel for the Calibration workspace.

Responsibilities
-----------------
- Show the outcome of the last calibration run (scale factor, status,
  validation messages, reprojection error for perspective).
- For perspective calibration: display the corrected image in a
  side-by-side comparison with the original.
- Provide a "Test Measurement" sub-panel (scale mode only) that lets
  the user click two points on the image and see the computed distance.
- Expose ``update_result()`` as the single public entry point.
- Expose ``clear()`` to reset between calibration attempts.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame, QGroupBox, QHBoxLayout, QLabel, QScrollArea,
    QSizePolicy, QSplitter, QVBoxLayout, QWidget,
)

from src.calibration.calibration_profile import (
    CalibrationProfile, CalibrationMethod, CalibrationStatus,
)
from src.gui.styles.theme_helper import current_colors
from src.gui.styles.theme import SPACING
from src.gui.utils.ui_helpers import UIHelpers
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


def _cv_to_pixmap(image: np.ndarray, max_w: int = 400, max_h: int = 300) -> Optional[QPixmap]:
    """Convert a BGR numpy image to a scaled QPixmap."""
    if image is None or image.size == 0:
        return None
    try:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        bytes_per_line = 3 * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        return pixmap.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    except Exception as exc:
        logger.warning("_cv_to_pixmap failed: %s", exc)
        return None


class CalibrationResultPanel(QWidget):
    """
    Displays calibration outcome: metrics, validation messages, and
    (for perspective calibration) the corrected image preview.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._profile: Optional[CalibrationProfile] = None
        self._setup_ui()
        self.clear()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(SPACING.SECTION_SPACING)
        layout.setContentsMargins(0, 0, 0, 0)

        # ── Status banner ────────────────────────────────────────────────
        self._status_banner = _StatusBanner()
        layout.addWidget(self._status_banner)

        # ── Metrics group ────────────────────────────────────────────────
        metrics_group = QGroupBox("Calibration Metrics")
        metrics_layout = QVBoxLayout(metrics_group)
        metrics_layout.setSpacing(6)
        metrics_layout.setContentsMargins(10, 10, 10, 10)

        self._metrics_label = QLabel("No calibration yet.")
        self._metrics_label.setWordWrap(True)
        self._metrics_label.setObjectName("metricsLabel")
        metrics_layout.addWidget(self._metrics_label)
        layout.addWidget(metrics_group)

        # ── Validation messages ──────────────────────────────────────────
        self._validation_group = QGroupBox("Validation")
        val_layout = QVBoxLayout(self._validation_group)
        val_layout.setSpacing(4)
        val_layout.setContentsMargins(10, 10, 10, 10)

        self._errors_label = QLabel()
        self._errors_label.setWordWrap(True)
        self._errors_label.setObjectName("errorsLabel")
        val_layout.addWidget(self._errors_label)

        self._warnings_label = QLabel()
        self._warnings_label.setWordWrap(True)
        self._warnings_label.setObjectName("warningsLabel")
        val_layout.addWidget(self._warnings_label)

        layout.addWidget(self._validation_group)
        self._validation_group.setVisible(False)

        # ── Image comparison (perspective only) ──────────────────────────
        self._images_group = QGroupBox("Image Comparison")
        images_layout = QHBoxLayout(self._images_group)
        images_layout.setSpacing(8)
        images_layout.setContentsMargins(8, 10, 8, 8)

        orig_col = QVBoxLayout()
        orig_col.addWidget(UIHelpers.create_label("Original", "secondary"))
        self._orig_image_label = _ImageLabel()
        orig_col.addWidget(self._orig_image_label)
        images_layout.addLayout(orig_col)

        corr_col = QVBoxLayout()
        corr_col.addWidget(UIHelpers.create_label("Corrected", "secondary"))
        self._corr_image_label = _ImageLabel()
        corr_col.addWidget(self._corr_image_label)
        images_layout.addLayout(corr_col)

        layout.addWidget(self._images_group)
        self._images_group.setVisible(False)

        layout.addStretch()
        self._do_style()

    def _do_style(self) -> None:
        C = current_colors()
        self.setStyleSheet(f"""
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
                background: transparent;
            }}
            QLabel#metricsLabel {{
                font-family: Consolas, monospace;
                font-size: 9pt;
                color: {C.TEXT_PRIMARY};
                background: transparent;
                padding: 4px;
            }}
            QLabel#errorsLabel {{
                color: {C.ERROR};
                font-size: 9pt;
                background: transparent;
            }}
            QLabel#warningsLabel {{
                color: {C.WARNING};
                font-size: 9pt;
                background: transparent;
            }}
        """)

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_style()
        self._status_banner.refresh_colors()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_result(
        self,
        profile: CalibrationProfile,
        original_image: Optional[np.ndarray] = None,
        corrected_image: Optional[np.ndarray] = None,
    ) -> None:
        """
        Display the result of a completed calibration.

        Parameters
        ----------
        profile : CalibrationProfile
            The profile produced by the engine.
        original_image : np.ndarray, optional
            Source image (shown in comparison for perspective).
        corrected_image : np.ndarray, optional
            Perspective-corrected image (perspective mode only).
        """
        self._profile = profile

        # Status banner
        is_ok = profile.is_usable or profile.status in (
            CalibrationStatus.VALID, CalibrationStatus.ACTIVE
        )
        self._status_banner.set_status(
            success=is_ok,
            message=(
                "Calibration successful — profile ready to save."
                if is_ok else
                "Calibration produced an invalid profile. See errors below."
            ),
        )

        # Metrics
        self._metrics_label.setText(self._build_metrics_text(profile))

        # Validation messages
        has_errors = bool(profile.validation.errors)
        has_warnings = bool(profile.validation.warnings)
        if has_errors:
            self._errors_label.setText(
                "Errors:\n" + "\n".join(f"  • {e}" for e in profile.validation.errors)
            )
        else:
            self._errors_label.setText("")

        if has_warnings:
            self._warnings_label.setText(
                "Warnings:\n" + "\n".join(f"  • {w}" for w in profile.validation.warnings)
            )
        else:
            self._warnings_label.setText("")

        self._validation_group.setVisible(has_errors or has_warnings)

        # Image comparison (perspective only)
        if (
            profile.method == CalibrationMethod.PERSPECTIVE
            and (original_image is not None or corrected_image is not None)
        ):
            if original_image is not None:
                px = _cv_to_pixmap(original_image, 340, 240)
                self._orig_image_label.set_pixmap(px)
            if corrected_image is not None:
                px = _cv_to_pixmap(corrected_image, 340, 240)
                self._corr_image_label.set_pixmap(px)
            self._images_group.setVisible(True)
        else:
            self._images_group.setVisible(False)

    def clear(self) -> None:
        """Reset the panel to its empty state."""
        self._profile = None
        self._status_banner.set_status(success=None, message="Run a calibration to see results.")
        self._metrics_label.setText("No calibration yet.")
        self._errors_label.setText("")
        self._warnings_label.setText("")
        self._validation_group.setVisible(False)
        self._images_group.setVisible(False)
        self._orig_image_label.clear_image()
        self._corr_image_label.clear_image()

    @property
    def current_profile(self) -> Optional[CalibrationProfile]:
        return self._profile

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_metrics_text(profile: CalibrationProfile) -> str:
        lines = [
            f"Method      : {profile.method.value}",
            f"Unit        : {profile.unit}",
            f"Status      : {profile.status.value}",
            f"Profile ID  : {profile.profile_id}",
            "",
        ]
        if profile.is_scale:
            lines += [
                f"Reference length : {profile.reference_length} {profile.unit}",
                f"Pixel distance   : {profile.reference_pixel_length:.2f} px",
                f"Pixels per unit  : {profile.pixels_per_unit:.6f} px/{profile.unit}",
            ]
            if profile.pixels_per_unit and profile.pixels_per_unit > 0:
                scale = 1.0 / profile.pixels_per_unit
                lines.append(
                    f"Units per pixel  : {scale:.6f} {profile.unit}/px"
                )
        else:
            lines += [
                f"Plane size       : {profile.plane_size}",
                f"Source img size  : {profile.source_image_size}",
                f"Has homography   : {profile.homography is not None}",
            ]
            reproj = profile.validation.metrics.get("reprojection_error")
            inliers = profile.validation.metrics.get("inlier_count")
            pts = profile.validation.metrics.get("point_count")
            if reproj is not None:
                lines.append(f"Reprojection err : {reproj:.4f}")
            if inliers is not None and pts is not None:
                lines.append(f"Inliers          : {inliers}/{pts}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sub-widgets
# ---------------------------------------------------------------------------

class _StatusBanner(QFrame):
    """Coloured banner showing calibration success / failure / idle."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(44)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)

        self._icon = QLabel("●")
        self._icon.setFixedWidth(20)
        layout.addWidget(self._icon)

        self._text = QLabel()
        self._text.setWordWrap(False)
        layout.addWidget(self._text, 1)

        self.set_status(success=None, message="Run a calibration to see results.")

    def set_status(self, success: Optional[bool], message: str) -> None:
        C = current_colors()
        if success is True:
            color = C.SUCCESS
            icon = "✓"
        elif success is False:
            color = C.ERROR
            icon = "✕"
        else:
            color = C.TEXT_SECONDARY
            icon = "●"

        self._icon.setText(icon)
        self._text.setText(message)
        self.setStyleSheet(f"""
            QFrame {{
                background: transparent;
                border: 1px solid {color};
                border-radius: 6px;
            }}
            QLabel {{
                background: transparent;
                color: {color};
                font-weight: 600;
                font-size: 10pt;
                border: none;
            }}
        """)

    def refresh_colors(self) -> None:
        # Re-apply current state with updated colors
        self.set_status(success=None, message=self._text.text())


class _ImageLabel(QLabel):
    """Fixed-size image display label with a placeholder."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(160, 120)
        self.setMaximumSize(360, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._do_style()
        self.setText("No image")

    def _do_style(self) -> None:
        C = current_colors()
        self.setStyleSheet(f"""
            QLabel {{
                background: {C.BACKGROUND_DARK};
                border: 1px solid {C.BORDER_SUBTLE};
                border-radius: 4px;
                color: {C.TEXT_SECONDARY};
                font-size: 9pt;
            }}
        """)

    def set_pixmap(self, pixmap: Optional[QPixmap]) -> None:
        if pixmap and not pixmap.isNull():
            self.setPixmap(pixmap)
        else:
            self.setText("No image")

    def clear_image(self) -> None:
        self.setPixmap(QPixmap())
        self.setText("No image")
