"""
calibration_image_viewer.py
============================
Interactive image viewer for the calibration workspace.

Responsibilities
-----------------
- Display an OpenCV image inside a scrollable, zoomable viewport.
- Accept mouse-click events and convert widget coordinates back to
  original image pixel coordinates (accounting for letterbox/padding,
  aspect-ratio scaling, zoom, and pan).
- Emit ``point_added`` whenever the user places a valid point.
- Render point markers, sequential labels, connecting lines, and the
  perspective quadrilateral on a live overlay.
- Provide zoom, fit-to-window, and clear-points controls.

Coordinate conversion
---------------------
The displayed image is *scaled* by Qt to fit (or zoom) the viewport.
The image may be letterboxed (black bars) when its aspect ratio
differs from the label's aspect ratio.

The conversion method ``widget_to_image()`` computes:

    img_x = (widget_x - offset_x) / scale
    img_y = (widget_y - offset_y) / scale

where ``offset_x, offset_y`` are the letterbox margins and ``scale``
is the ratio of displayed size to original image size.

This guarantees that calibration always works in original image space.
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import Qt, QPoint, QRect, Signal
from PySide6.QtGui import (
    QColor, QCursor, QImage, QMouseEvent, QPainter, QPen, QPixmap,
    QWheelEvent, QFont,
)
from PySide6.QtWidgets import (
    QLabel, QScrollArea, QSizePolicy, QWidget,
)

from src.gui.styles.theme_helper import current_colors
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Maximum number of points per calibration type
MAX_SCALE_POINTS = 2
MAX_PERSPECTIVE_POINTS = 4

# Point display
POINT_RADIUS = 6
LINE_WIDTH = 2


class CalibrationImageViewer(QScrollArea):
    """
    Interactive image viewer that accepts mouse clicks for point
    selection and renders calibration overlays.

    Signals
    -------
    point_added : tuple[float, float]
        Emitted with original-image (x, y) whenever a new point is
        placed.
    points_changed : list
        Emitted whenever the full point list changes (add or remove).
    """

    point_added = Signal(tuple)
    points_changed = Signal(list)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        # Original full-resolution image (never modified)
        self._original_image: Optional[np.ndarray] = None

        # Points in original image coordinates
        self._points: List[Tuple[float, float]] = []

        # Mode: "scale" (max 2 pts) | "perspective" (max 4 pts) | "none"
        self._mode: str = "none"

        # Zoom / pan state
        self._zoom: float = 1.0
        self._fit_to_window: bool = True

        # Overlay annotation from the last calibration result
        self._overlay_image: Optional[np.ndarray] = None
        self._show_overlay: bool = False

        self._setup_ui()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        self._canvas = _ClickableLabel(self)
        self._canvas.setAlignment(Qt.AlignCenter)
        self._canvas.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding
        )
        self._canvas.mouse_pressed.connect(self._on_canvas_click)

        self.setWidget(self._canvas)
        self.setWidgetResizable(True)
        self.setAlignment(Qt.AlignCenter)
        self._do_style()
        self._show_placeholder()

    def _do_style(self) -> None:
        C = current_colors()
        self.setStyleSheet(f"""
            QScrollArea {{
                background: {C.BACKGROUND_DARK};
                border: none;
            }}
        """)
        self._canvas.setStyleSheet(f"""
            QLabel {{
                background: {C.BACKGROUND_DARK};
            }}
        """)

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_style()
        self._refresh_display()

    # ------------------------------------------------------------------
    # Public API — image loading
    # ------------------------------------------------------------------

    def load_image(self, image: np.ndarray) -> bool:
        """
        Set a new image.  Clears all points and resets zoom.

        Parameters
        ----------
        image : np.ndarray
            BGR or grayscale OpenCV image.

        Returns
        -------
        bool
            True when the image was accepted.
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            logger.warning("CalibrationImageViewer: invalid image supplied.")
            return False

        self._original_image = image.copy()
        self._overlay_image = None
        self._show_overlay = False
        self._points = []
        self._zoom = 1.0
        self._refresh_display()
        self.points_changed.emit(list(self._points))
        logger.debug(
            "CalibrationImageViewer: loaded image %dx%d.",
            image.shape[1], image.shape[0],
        )
        return True

    def set_overlay_image(self, image: np.ndarray) -> None:
        """Display a pre-annotated overlay image (e.g. corrected perspective)."""
        self._overlay_image = image
        self._show_overlay = True
        self._refresh_display()

    def hide_overlay(self) -> None:
        """Return to displaying the original image with point overlays."""
        self._show_overlay = False
        self._refresh_display()

    def clear_image(self) -> None:
        """Remove the current image and all points."""
        self._original_image = None
        self._overlay_image = None
        self._show_overlay = False
        self._points = []
        self._show_placeholder()
        self.points_changed.emit([])

    # ------------------------------------------------------------------
    # Public API — calibration mode
    # ------------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        """
        Set the point-selection mode.

        Parameters
        ----------
        mode : str
            One of ``"scale"``, ``"perspective"``, ``"none"``.
        """
        if mode not in ("scale", "perspective", "none"):
            logger.warning("Unknown calibration mode: %s", mode)
            mode = "none"
        self._mode = mode
        cursor = Qt.CrossCursor if mode != "none" else Qt.ArrowCursor
        self._canvas.setCursor(QCursor(cursor))
        logger.debug("CalibrationImageViewer mode → %s", mode)

    def set_accepting_points(self, accept: bool) -> None:
        """Enable or disable mouse-click point placement."""
        if accept:
            cursor = Qt.CrossCursor if self._mode != "none" else Qt.ArrowCursor
        else:
            cursor = Qt.ArrowCursor
        self._canvas.setCursor(QCursor(cursor))
        self._canvas.set_accepting(accept)

    # ------------------------------------------------------------------
    # Public API — point management
    # ------------------------------------------------------------------

    @property
    def points(self) -> List[Tuple[float, float]]:
        """Current calibration points in original image coordinates."""
        return list(self._points)

    def clear_points(self) -> None:
        """Remove all selected points."""
        self._points = []
        self._refresh_display()
        self.points_changed.emit([])

    def undo_last_point(self) -> None:
        """Remove the most recently added point."""
        if self._points:
            self._points.pop()
            self._refresh_display()
            self.points_changed.emit(list(self._points))

    def set_points(self, points: List[Tuple[float, float]]) -> None:
        """Programmatically set the point list (original image coords)."""
        self._points = list(points)
        self._refresh_display()
        self.points_changed.emit(list(self._points))

    # ------------------------------------------------------------------
    # Public API — zoom / view
    # ------------------------------------------------------------------

    def zoom_in(self) -> None:
        self._fit_to_window = False
        self._zoom = min(self._zoom * 1.25, 8.0)
        self._refresh_display()

    def zoom_out(self) -> None:
        self._fit_to_window = False
        self._zoom = max(self._zoom / 1.25, 0.1)
        self._refresh_display()

    def fit_to_window(self) -> None:
        self._fit_to_window = True
        self._zoom = 1.0
        self._refresh_display()

    def reset_view(self) -> None:
        self._fit_to_window = False
        self._zoom = 1.0
        self._refresh_display()

    # ------------------------------------------------------------------
    # Coordinate conversion
    # ------------------------------------------------------------------

    def widget_to_image(
        self, widget_x: float, widget_y: float
    ) -> Optional[Tuple[float, float]]:
        """
        Convert a click position inside the canvas widget to original
        image pixel coordinates.

        The canvas label may have a different size than the pixmap it
        shows; Qt centres the pixmap inside the label.  We need to
        subtract the padding (letterbox offset) and divide by the
        display scale.

        Returns None when the click is outside the actual image area.
        """
        if self._original_image is None:
            return None

        img_h, img_w = self._original_image.shape[:2]
        display_w, display_h = self._get_display_size()

        # Compute the letterbox offset inside the canvas label
        label_w = self._canvas.width()
        label_h = self._canvas.height()
        offset_x = max((label_w - display_w) // 2, 0)
        offset_y = max((label_h - display_h) // 2, 0)

        # Click relative to the pixmap's top-left corner
        px = widget_x - offset_x
        py = widget_y - offset_y

        # Reject clicks that land in the padding area
        if px < 0 or py < 0 or px >= display_w or py >= display_h:
            return None

        # Scale back to original image coordinates
        scale_x = img_w / display_w
        scale_y = img_h / display_h
        img_x = px * scale_x
        img_y = py * scale_y

        # Clamp to image bounds
        img_x = max(0.0, min(img_x, img_w - 1))
        img_y = max(0.0, min(img_y, img_h - 1))

        return (img_x, img_y)

    def image_to_widget(
        self, img_x: float, img_y: float
    ) -> Optional[Tuple[float, float]]:
        """
        Convert original image coordinates to canvas-label widget
        coordinates (for overlay drawing).
        """
        if self._original_image is None:
            return None

        img_h, img_w = self._original_image.shape[:2]
        display_w, display_h = self._get_display_size()

        label_w = self._canvas.width()
        label_h = self._canvas.height()
        offset_x = max((label_w - display_w) // 2, 0)
        offset_y = max((label_h - display_h) // 2, 0)

        scale_x = display_w / img_w
        scale_y = display_h / img_h

        wx = offset_x + img_x * scale_x
        wy = offset_y + img_y * scale_y
        return (wx, wy)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_display_size(self) -> Tuple[int, int]:
        """
        Compute the pixel size of the scaled image inside the canvas,
        respecting aspect ratio.
        """
        if self._original_image is None:
            return (self._canvas.width(), self._canvas.height())

        img_h, img_w = self._original_image.shape[:2]

        if self._fit_to_window:
            avail_w = max(self._canvas.width(), 1)
            avail_h = max(self._canvas.height(), 1)
            scale = min(avail_w / img_w, avail_h / img_h)
        else:
            scale = self._zoom

        return (max(int(img_w * scale), 1), max(int(img_h * scale), 1))

    def _refresh_display(self) -> None:
        """Rebuild and paint the pixmap into the canvas label."""
        if self._original_image is None:
            self._show_placeholder()
            return

        # Choose source: overlay image (corrected view) or original
        if self._show_overlay and self._overlay_image is not None:
            source = self._overlay_image
        else:
            source = self._original_image

        # Draw point overlays on a copy
        canvas_img = source.copy()
        if len(canvas_img.shape) == 2:
            canvas_img = cv2.cvtColor(canvas_img, cv2.COLOR_GRAY2BGR)

        self._draw_overlays(canvas_img)

        # Convert to QPixmap
        rgb = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        bytes_per_line = 3 * w
        qimg = QImage(
            rgb.data, w, h, bytes_per_line, QImage.Format_RGB888
        )
        pixmap = QPixmap.fromImage(qimg)

        # Scale to display size
        display_w, display_h = self._get_display_size()
        scaled = pixmap.scaled(
            display_w, display_h,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )

        self._canvas.setPixmap(scaled)
        self._canvas.adjustSize()

    def _draw_overlays(self, canvas: np.ndarray) -> None:
        """Draw points, lines, and polygon on ``canvas`` (in-place, BGR)."""
        if not self._points:
            return

        # --- Draw connecting line / quadrilateral outline ----------------
        if self._mode == "scale" and len(self._points) >= 2:
            p1 = (int(self._points[0][0]), int(self._points[0][1]))
            p2 = (int(self._points[1][0]), int(self._points[1][1]))
            cv2.line(canvas, p1, p2, (0, 255, 255), LINE_WIDTH, cv2.LINE_AA)

            # Midpoint distance label
            dist = math.hypot(
                self._points[1][0] - self._points[0][0],
                self._points[1][1] - self._points[0][1],
            )
            mid = (
                int((p1[0] + p2[0]) / 2),
                int((p1[1] + p2[1]) / 2 - 8),
            )
            cv2.putText(
                canvas, f"{dist:.1f} px",
                mid, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 255), 1, cv2.LINE_AA,
            )

        elif self._mode == "perspective" and len(self._points) >= 2:
            pts = [(int(p[0]), int(p[1])) for p in self._points]
            # Connect points in order and close when 4 are present
            for i in range(len(pts) - 1):
                cv2.line(
                    canvas, pts[i], pts[i + 1],
                    (255, 0, 255), LINE_WIDTH, cv2.LINE_AA,
                )
            if len(pts) == 4:
                cv2.line(
                    canvas, pts[3], pts[0],
                    (255, 0, 255), LINE_WIDTH, cv2.LINE_AA,
                )

        # --- Draw point markers ------------------------------------------
        for idx, (px, py) in enumerate(self._points):
            cx, cy = int(px), int(py)
            # Filled circle
            cv2.circle(canvas, (cx, cy), POINT_RADIUS, (0, 0, 255), -1)
            # White outline
            cv2.circle(canvas, (cx, cy), POINT_RADIUS, (255, 255, 255), 1)
            # Label
            label = f"P{idx + 1}"
            cv2.putText(
                canvas, label,
                (cx + POINT_RADIUS + 3, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

    def _show_placeholder(self) -> None:
        C = current_colors()
        self._canvas.setText(
            "Load an image to begin calibration.\n\n"
            "Use the Load Image button in the toolbar above."
        )
        self._canvas.setStyleSheet(f"""
            QLabel {{
                background: {C.BACKGROUND_DARK};
                color: {C.TEXT_SECONDARY};
                font-size: 13pt;
                padding: 40px;
            }}
        """)
        self._canvas.setAlignment(Qt.AlignCenter)

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_canvas_click(self, pos: QPoint) -> None:
        """Handle a click on the canvas label."""
        if self._original_image is None:
            return

        coords = self.widget_to_image(pos.x(), pos.y())
        if coords is None:
            return  # Click was in letterbox padding

        # Enforce maximum point count per mode
        max_pts = {
            "scale": MAX_SCALE_POINTS,
            "perspective": MAX_PERSPECTIVE_POINTS,
            "none": 0,
        }.get(self._mode, 0)

        if max_pts == 0:
            return

        if len(self._points) >= max_pts:
            # Replace the last point when at capacity
            self._points[-1] = coords
        else:
            self._points.append(coords)

        logger.debug(
            "Point added: (%.1f, %.1f) [image coords]. Total: %d",
            coords[0], coords[1], len(self._points),
        )
        self._refresh_display()
        self.point_added.emit(coords)
        self.points_changed.emit(list(self._points))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_to_window:
            self._refresh_display()

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom with Ctrl+scroll."""
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self.zoom_in()
            else:
                self.zoom_out()
        else:
            super().wheelEvent(event)


# ---------------------------------------------------------------------------
# Internal helper widget
# ---------------------------------------------------------------------------

class _ClickableLabel(QLabel):
    """A QLabel that emits a signal on mouse press."""

    mouse_pressed = Signal(QPoint)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._accepting = True

    def set_accepting(self, value: bool) -> None:
        self._accepting = value

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._accepting and event.button() == Qt.LeftButton:
            self.mouse_pressed.emit(event.pos())
        super().mousePressEvent(event)
