"""
yolo.yolo_visualizer
--------------------
OpenCV-based visualization of YOLO detection results.

For every detected object, the visualizer draws:
- A bounding rectangle.
- The object class name and confidence score.
- The object ID (optional).

An overlay showing total detection count, model name, and inference time
can be toggled via constructor flags.

The visualizer always works on a copy of the input image — the original
frame is never modified.

Usage
-----
    from src.yolo import YOLOVisualizer

    vis = YOLOVisualizer()
    annotated = vis.draw(frame, result)

    cv2.imshow("YOLO Detections", annotated)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from src.yolo.yolo_result import YOLOResult, YOLODetection
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Default color palette — 20 visually distinct BGR colors
# ---------------------------------------------------------------------------
_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (0,   114, 189),   # blue
    (217,  83,  25),   # orange
    (237, 177,  32),   # yellow
    ( 59, 148, 100),   # green
    (119, 172,  48),   # lime
    (100, 100, 200),   # purple-blue
    (162, 128, 183),   # lavender
    (  0, 128, 128),   # teal
    (230,  97,   0),   # dark orange
    (  0, 190, 240),   # sky blue
    (  0, 200,   0),   # bright green
    (200,   0,   0),   # red
    ( 50,  50, 220),   # cobalt
    (  0, 170, 100),   # emerald
    (220, 220,   0),   # gold
    (155,  48, 255),   # violet
    (  0,  60, 255),   # royal blue
    (255,  85,   0),   # vermillion
    (120, 200, 160),   # mint
    (200,  80, 160),   # rose
)


def _class_color(class_id: int) -> Tuple[int, int, int]:
    """Return a deterministic BGR color for the given class ID."""
    return _PALETTE[class_id % len(_PALETTE)]


class YOLOVisualizer:
    """
    Draws YOLO detection results onto a copy of an image using OpenCV.

    Parameters
    ----------
    show_bboxes : bool
        Draw bounding rectangles (default: True).
    show_labels : bool
        Draw class name and confidence labels (default: True).
    show_object_ids : bool
        Include object ID in the label text (default: True).
    show_overlay : bool
        Draw the top-left summary overlay (count, model, time) (default: True).
    box_thickness : int
        Bounding rectangle line thickness in pixels (default: 2).
    font_scale : float
        OpenCV font scale for label text (default: 0.55).
    font_thickness : int
        Label text stroke thickness (default: 1).
    label_bg_alpha : float
        Background fill opacity for label boxes in [0.0, 1.0] (default: 0.6).
    """

    def __init__(
        self,
        show_bboxes: bool = True,
        show_labels: bool = True,
        show_object_ids: bool = True,
        show_overlay: bool = True,
        box_thickness: int = 2,
        font_scale: float = 0.55,
        font_thickness: int = 1,
        label_bg_alpha: float = 0.6,
    ) -> None:
        self.show_bboxes = show_bboxes
        self.show_labels = show_labels
        self.show_object_ids = show_object_ids
        self.show_overlay = show_overlay
        self.box_thickness = max(1, int(box_thickness))
        self.font_scale = max(0.3, float(font_scale))
        self.font_thickness = max(1, int(font_thickness))
        self.label_bg_alpha = float(max(0.0, min(1.0, label_bg_alpha)))

        self._font = cv2.FONT_HERSHEY_SIMPLEX

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def draw(
        self,
        image: np.ndarray,
        result: YOLOResult,
    ) -> np.ndarray:
        """
        Draw all detections onto a copy of the image.

        Parameters
        ----------
        image : np.ndarray
            Original BGR uint8 image.  Never modified.
        result : YOLOResult
            YOLO detection result to visualize.

        Returns
        -------
        np.ndarray
            Annotated BGR uint8 image (same size as input).

        Notes
        -----
        Returns the original image copy unchanged when ``result.detection_count``
        is zero (or when all draw flags are False).  The overlay is still
        drawn when ``show_overlay=True``.
        """
        if image is None or not isinstance(image, np.ndarray):
            logger.warning("YOLOVisualizer.draw: invalid image input.")
            return image

        # Always work on a copy — never modify the caller's frame
        annotated = image.copy()

        # Draw individual detections
        for detection in result.detections:
            self._draw_detection(annotated, detection)

        # Draw summary overlay
        if self.show_overlay:
            self._draw_overlay(annotated, result)

        return annotated

    def draw_single(
        self,
        image: np.ndarray,
        detection: YOLODetection,
    ) -> np.ndarray:
        """
        Draw a single detection onto a copy of the image.

        Parameters
        ----------
        image : np.ndarray
            Original BGR uint8 image.
        detection : YOLODetection
            Single detection to draw.

        Returns
        -------
        np.ndarray
            Annotated copy.
        """
        annotated = image.copy()
        self._draw_detection(annotated, detection)
        return annotated

    # ------------------------------------------------------------------
    # Private drawing helpers
    # ------------------------------------------------------------------

    def _draw_detection(
        self,
        canvas: np.ndarray,
        det: YOLODetection,
    ) -> None:
        """Draw one detection (bbox + label) onto the canvas in-place."""
        color = _class_color(det.class_id)
        h, w = canvas.shape[:2]

        # --- Bounding box ---
        if self.show_bboxes:
            pt1 = (det.x, det.y)
            pt2 = (det.x2, det.y2)
            cv2.rectangle(canvas, pt1, pt2, color, self.box_thickness)

        # --- Label text ---
        if self.show_labels:
            if self.show_object_ids:
                label = f"#{det.object_id} {det.class_name} {det.confidence:.2f}"
            else:
                label = f"{det.class_name} {det.confidence:.2f}"

            self._draw_label(
                canvas, label, det.x, det.y,
                color=color, h_max=h, w_max=w,
            )

    def _draw_label(
        self,
        canvas: np.ndarray,
        text: str,
        x: int,
        y: int,
        color: Tuple[int, int, int],
        h_max: int,
        w_max: int,
    ) -> None:
        """Draw a text label with a filled background box."""
        (text_w, text_h), baseline = cv2.getTextSize(
            text, self._font, self.font_scale, self.font_thickness
        )
        pad = 4

        # Position label above the bounding-box top edge; flip below if too high
        label_y_top = y - text_h - 2 * pad - baseline
        label_y_bottom = y

        if label_y_top < 0:
            # Flip: draw label inside the top of the box
            label_y_top = y
            label_y_bottom = y + text_h + 2 * pad + baseline

        # Clamp to image boundaries
        label_y_top = max(0, label_y_top)
        label_y_bottom = min(h_max, label_y_bottom)
        label_x_right = min(w_max, x + text_w + 2 * pad)
        label_x_left = max(0, x)

        # Semi-transparent background
        if self.label_bg_alpha > 0.0 and label_y_bottom > label_y_top:
            overlay = canvas.copy()
            cv2.rectangle(
                overlay,
                (label_x_left, label_y_top),
                (label_x_right, label_y_bottom),
                color,
                cv2.FILLED,
            )
            cv2.addWeighted(
                overlay, self.label_bg_alpha,
                canvas, 1.0 - self.label_bg_alpha,
                0.0, canvas,
            )

        # Text
        text_x = label_x_left + pad
        text_y = label_y_bottom - pad - baseline
        text_y = max(text_h, text_y)  # ensure text top stays on screen

        cv2.putText(
            canvas, text,
            (text_x, text_y),
            self._font,
            self.font_scale,
            (255, 255, 255),   # white text on colored background
            self.font_thickness,
            cv2.LINE_AA,
        )

    def _draw_overlay(
        self,
        canvas: np.ndarray,
        result: YOLOResult,
    ) -> None:
        """Draw the top-left summary overlay onto the canvas in-place."""
        lines = [
            f"Detections: {result.detection_count}",
            f"Model: {result.model_name}",
            f"Device: {result.inference_device}",
            f"Inference: {result.inference_time_ms:.1f}ms",
        ]

        h, w = canvas.shape[:2]
        x, y = 8, 8
        line_h = int(self.font_scale * 28) + 4
        pad = 6

        # Measure longest line for background width
        max_w = max(
            cv2.getTextSize(
                line, self._font, self.font_scale * 0.85, self.font_thickness
            )[0][0]
            for line in lines
        )
        bg_w = max_w + 2 * pad
        bg_h = len(lines) * line_h + 2 * pad

        # Clamp background to image bounds
        bg_w = min(bg_w, w - x)
        bg_h = min(bg_h, h - y)

        # Semi-transparent dark background
        overlay = canvas.copy()
        cv2.rectangle(
            overlay,
            (x, y),
            (x + bg_w, y + bg_h),
            (0, 0, 0),
            cv2.FILLED,
        )
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0.0, canvas)

        # Text lines
        for i, line in enumerate(lines):
            ty = y + pad + (i + 1) * line_h - 4
            if ty >= h:
                break
            cv2.putText(
                canvas, line,
                (x + pad, ty),
                self._font,
                self.font_scale * 0.85,
                (220, 220, 220),
                self.font_thickness,
                cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"YOLOVisualizer("
            f"bboxes={self.show_bboxes}, "
            f"labels={self.show_labels}, "
            f"ids={self.show_object_ids}, "
            f"overlay={self.show_overlay})"
        )
