"""
measurement.measurement_visualizer
-----------------------------------
Overlay measurement annotations onto images (Phase 7).

MeasurementVisualizer draws physical measurement values (width,
height, area, perimeter, object IDs) near each detected object.  It
creates a **new annotated image** and never modifies the original
frame.

The overlay includes:
- Object ID.
- Width and height (with unit).
- Area (with unit).
- Perimeter (optional, with unit).
- Center coordinates (optional, in pixels and/or plane).
- A bounding-box rectangle around each object.

Failed measurements are distinguished by colour and marked with a
status message (e.g. "CALIBRATION_REQUIRED").

Design principles
-----------------
- The original image is never modified.
- Label placement is automatic, attempting to avoid clipping at
  image edges.
- Each toggle (show_object_id, show_dimensions, show_area, etc.) is
  independently configurable.
- Failed measurements are visually distinct from successful ones.
- The visualizer has no measurement logic — it only displays data
  already computed by the engine.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

from src.detection.detection_result import BoundingBox, DetectionResult
from src.measurement.exceptions import MeasurementVisualizationError
from src.measurement.measurement_config import MeasurementConfig
from src.measurement.measurement_converter import UnitConverter
from src.measurement.measurement_result import (
    MeasurementResult,
    MeasurementStatus,
    ObjectMeasurement,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class MeasurementVisualizer:
    """
    Draws measurement overlays onto images.

    Parameters
    ----------
    config : MeasurementConfig, optional
        Configuration controlling label visibility, colours,
        typography, and precision.  Defaults to
        ``MeasurementConfig()``.
    """

    def __init__(self, config: Optional[MeasurementConfig] = None) -> None:
        self._config = config or MeasurementConfig()

    @property
    def config(self) -> MeasurementConfig:
        """The active configuration."""
        return self._config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def draw(
        self,
        image: np.ndarray,
        detection_result: DetectionResult,
        measurement_result: MeasurementResult,
    ) -> np.ndarray:
        """
        Draw measurement annotations onto a copy of the image.

        Parameters
        ----------
        image : np.ndarray
            Original image (unchanged).
        detection_result : DetectionResult
            Phase 5 detection output providing bounding boxes.
        measurement_result : MeasurementResult
            Phase 7 measurement output providing physical values.

        Returns
        -------
        np.ndarray
            New image with annotations overlaid.

        Raises
        ------
        MeasurementVisualizationError
            When the image is invalid or drawing fails.
        """
        if image is None or not isinstance(image, np.ndarray):
            raise MeasurementVisualizationError(
                "Image must be a numpy array, got "
                f"{type(image).__name__}."
            )
        if image.size == 0:
            raise MeasurementVisualizationError("Image is empty.")

        annotated = image.copy()
        logger.debug(
            "Drawing measurements for %d object(s).",
            measurement_result.total_objects,
        )

        for detected_obj in detection_result.objects:
            measurement = measurement_result.get_measurement(
                detected_obj.object_id
            )
            if measurement is None:
                logger.warning(
                    "No measurement for object %d; skipping overlay.",
                    detected_obj.object_id,
                )
                continue
            self._draw_object(annotated, detected_obj.bbox, measurement)

        return annotated

    # ------------------------------------------------------------------
    # Per-object drawing
    # ------------------------------------------------------------------

    def _draw_object(
        self,
        image: np.ndarray,
        bbox: BoundingBox,
        measurement: ObjectMeasurement,
    ) -> None:
        """
        Draw one object's bounding box and measurement label.
        """
        is_success = measurement.is_successful
        color = (
            self._config.box_color if is_success
            else self._config.failed_color
        )

        # Draw bounding box.
        cv2.rectangle(
            image,
            (bbox.x, bbox.y),
            (bbox.x2, bbox.y2),
            color,
            self._config.line_thickness,
        )

        # Build and draw label.
        label_lines = self._build_label_lines(measurement)
        if label_lines:
            self._draw_label(image, bbox, label_lines, is_success)

    # ------------------------------------------------------------------
    # Label construction
    # ------------------------------------------------------------------

    def _build_label_lines(
        self, measurement: ObjectMeasurement
    ) -> list[str]:
        """
        Build the multi-line text label for one object.

        Returns
        -------
        list[str]
            One line per requested field.  Empty when no fields are
            enabled.
        """
        lines = []
        cfg = self._config
        prec = cfg.precision

        # Object ID.
        if cfg.show_object_id:
            lines.append(f"ID: {measurement.object_id}")

        # Status for failed measurements.
        if not measurement.is_successful:
            lines.append(f"Status: {measurement.status.value}")
            if measurement.validation_messages:
                lines.append(measurement.validation_messages[0][:40])
            return lines

        # Width and height.
        if cfg.show_dimensions:
            w, h = measurement.width, measurement.height
            if w is not None and h is not None:
                if cfg.show_units:
                    lines.append(
                        f"W: {w:.{prec}f} {measurement.length_unit}"
                    )
                    lines.append(
                        f"H: {h:.{prec}f} {measurement.length_unit}"
                    )
                else:
                    lines.append(f"W: {w:.{prec}f}")
                    lines.append(f"H: {h:.{prec}f}")

        # Area.
        if cfg.show_area and measurement.area is not None:
            if cfg.show_units:
                area_str = UnitConverter.format_area(
                    measurement.area,
                    measurement.area_unit,
                    prec,
                )
                lines.append(f"A: {area_str}")
            else:
                lines.append(f"A: {measurement.area:.{prec}f}")

        # Perimeter.
        if cfg.show_perimeter and measurement.perimeter is not None:
            if cfg.show_units:
                lines.append(
                    f"P: {measurement.perimeter:.{prec}f} "
                    f"{measurement.length_unit}"
                )
            else:
                lines.append(f"P: {measurement.perimeter:.{prec}f}")

        # Center (pixel coordinates).
        if cfg.show_center:
            lines.append(
                f"Ctr: ({measurement.center_x_px:.1f}, "
                f"{measurement.center_y_px:.1f}) px"
            )

        return lines

    # ------------------------------------------------------------------
    # Label rendering
    # ------------------------------------------------------------------

    def _draw_label(
        self,
        image: np.ndarray,
        bbox: BoundingBox,
        lines: list[str],
        is_success: bool,
    ) -> None:
        """
        Render a multi-line text label near the bounding box.

        The label is placed above the bbox when possible, below
        when it would be clipped at the top.
        """
        cfg = self._config
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = cfg.font_scale
        font_thickness = cfg.font_thickness
        margin = cfg.label_margin

        # Measure text dimensions.
        line_heights = []
        line_widths = []
        for line in lines:
            (w, h), baseline = cv2.getTextSize(
                line, font, font_scale, font_thickness
            )
            line_widths.append(w)
            line_heights.append(h + baseline)

        max_width = max(line_widths) if line_widths else 0
        total_height = sum(line_heights) + margin * (len(lines) - 1)

        # Choose label position: above bbox, or below if clipped.
        label_y_top = bbox.y - total_height - margin * 2
        if label_y_top < 0:
            label_y_top = bbox.y2 + margin

        label_x = bbox.x

        # Draw semi-transparent background rectangle.
        bg_x1 = max(0, label_x)
        bg_y1 = max(0, label_y_top)
        bg_x2 = min(image.shape[1], label_x + max_width + margin * 2)
        bg_y2 = min(
            image.shape[0], label_y_top + total_height + margin * 2
        )

        overlay = image.copy()
        cv2.rectangle(
            overlay,
            (bg_x1, bg_y1),
            (bg_x2, bg_y2),
            cfg.label_bg_color,
            -1,
        )
        alpha = 0.6
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

        # Draw text lines.
        text_color = (
            cfg.label_color if is_success else cfg.failed_color
        )
        y_offset = label_y_top + margin
        for line, h in zip(lines, line_heights):
            y_offset += h
            cv2.putText(
                image,
                line,
                (label_x + margin, y_offset),
                font,
                font_scale,
                text_color,
                font_thickness,
                cv2.LINE_AA,
            )
            y_offset += margin

    # ------------------------------------------------------------------
    # Convenience wrapper
    # ------------------------------------------------------------------

    def draw_simple(
        self,
        image: np.ndarray,
        measurement_result: MeasurementResult,
    ) -> np.ndarray:
        """
        Simplified drawing when DetectionResult is unavailable.

        Uses pixel-space centres from the measurement result to place
        labels; bounding boxes are not drawn since we don't have the
        bbox geometry.
        """
        if image is None or not isinstance(image, np.ndarray):
            raise MeasurementVisualizationError(
                "Image must be a numpy array."
            )
        if image.size == 0:
            raise MeasurementVisualizationError("Image is empty.")

        annotated = image.copy()

        for m in measurement_result.measurements:
            label_lines = self._build_label_lines(m)
            if not label_lines:
                continue
            # Place label at the object centre (no bounding box).
            x = int(m.center_x_px)
            y = int(m.center_y_px)
            self._draw_simple_label(annotated, x, y, label_lines, m.is_successful)

        return annotated

    def _draw_simple_label(
        self,
        image: np.ndarray,
        x: int,
        y: int,
        lines: list[str],
        is_success: bool,
    ) -> None:
        """Draw label at a point without a bounding box."""
        cfg = self._config
        font = cv2.FONT_HERSHEY_SIMPLEX
        margin = cfg.label_margin

        y_offset = y
        text_color = (
            cfg.label_color if is_success else cfg.failed_color
        )
        for line in lines:
            (w, h), baseline = cv2.getTextSize(
                line, font, cfg.font_scale, cfg.font_thickness
            )
            y_offset += h + baseline + margin
            cv2.putText(
                image,
                line,
                (x, y_offset),
                font,
                cfg.font_scale,
                text_color,
                cfg.font_thickness,
                cv2.LINE_AA,
            )
