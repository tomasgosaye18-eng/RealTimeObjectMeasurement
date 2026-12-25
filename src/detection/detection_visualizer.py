"""
detection.detection_visualizer
-------------------------------
Annotated-output rendering for the detection pipeline.

DetectionVisualizer draws detection results onto a copy of the
original frame and returns the annotated image.  The input frame is
never modified.

Drawn elements (each independently toggleable via DetectionConfig):

- Accepted contour outlines        (``show_contours``)
- Bounding rectangles              (``show_bboxes``)
- Object IDs                       (``show_object_labels``)
- Bounding-box dimensions in px    (``show_dimension_labels``)
- Total detected-object count      (``show_count``)

Only pixel dimensions are ever drawn - no physical units (cm, mm)
appear in any label, by design of this phase.

Usage
-----
    from src.detection import ContourDetector, DetectionVisualizer

    detector = ContourDetector()
    viz      = DetectionVisualizer()

    result = detector.detect(binary_mask)
    annotated = viz.draw(original_frame, result)
    cv2.imshow("Detections", annotated)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.detection.detection_config import DetectionConfig
from src.detection.detection_result import DetectedObject, DetectionResult
from src.detection.exceptions import DetectionVisualizationError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Font used for all labels
_LABEL_FONT: int = cv2.FONT_HERSHEY_SIMPLEX

# Vertical offset (pixels) between stacked labels above a bounding box
_LABEL_LINE_OFFSET: int = 16

# Margin (pixels) from the image edge for the count banner
_COUNT_MARGIN: int = 10


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _validate_frame(frame: Optional[np.ndarray]) -> None:
    """Raise DetectionVisualizationError when *frame* is not drawable."""
    if frame is None:
        raise DetectionVisualizationError("Frame must not be None.")
    if not isinstance(frame, np.ndarray):
        raise DetectionVisualizationError(
            f"Frame must be a numpy.ndarray, got {type(frame).__name__}."
        )
    if frame.size == 0:
        raise DetectionVisualizationError("Frame is empty (zero elements).")
    if frame.ndim not in (2, 3):
        raise DetectionVisualizationError(
            f"Frame must be 2-D (grayscale) or 3-D (color), "
            f"got {frame.ndim}-D."
        )


# ---------------------------------------------------------------------------
# DetectionVisualizer
# ---------------------------------------------------------------------------

class DetectionVisualizer:
    """
    Render detection results onto an annotated copy of a frame.

    Parameters
    ----------
    config:
        Detection configuration supplying colours, thicknesses,
        fonts, and the per-element display toggles.

    Attributes
    ----------
    _config : DetectionConfig
        Active visualization configuration.
    _frames_annotated : int
        Total ``draw`` calls since construction.

    Notes
    -----
    The original frame is **never modified**; ``draw`` always
    returns a new array.  Grayscale frames are automatically
    converted to BGR so colour annotations are visible.
    """

    def __init__(self, config: Optional[DetectionConfig] = None) -> None:
        self._config: DetectionConfig = config or DetectionConfig()
        self._frames_annotated: int = 0
        logger.debug("DetectionVisualizer initialised.")

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @property
    def config(self) -> DetectionConfig:
        """Return the active configuration."""
        return self._config

    def update_config(self, config: DetectionConfig) -> None:
        """Replace the active configuration."""
        self._config = config
        logger.debug("DetectionVisualizer config updated.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def draw(
        self,
        frame: np.ndarray,
        result: DetectionResult,
        config: Optional[DetectionConfig] = None,
    ) -> np.ndarray:
        """
        Draw the detection result onto a copy of *frame*.

        Parameters
        ----------
        frame:
            Original image (grayscale or BGR, uint8).  The mask that
            produced *result* should have the same ``(H, W)``.
        result:
            ``DetectionResult`` from ``ContourDetector.detect``.
        config:
            Optional per-call configuration override.

        Returns
        -------
        np.ndarray
            Annotated BGR image - a new array; *frame* is untouched.

        Raises
        ------
        DetectionVisualizationError
            If the frame is invalid or its dimensions do not match
            the mask the detection ran on.
        """
        _validate_frame(frame)
        cfg = config if config is not None else self._config

        # Dimension consistency with the detection result
        if result.mask_shape is not None:
            if frame.shape[:2] != tuple(result.mask_shape):
                raise DetectionVisualizationError(
                    f"Frame dimensions {frame.shape[:2]} do not match "
                    f"the detection mask dimensions "
                    f"{tuple(result.mask_shape)}."
                )

        # Work on a BGR copy so colour annotations are visible;
        # the original frame is never modified.
        canvas: np.ndarray = (
            cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            if frame.ndim == 2
            else frame.copy()
        )

        if result.has_objects():
            if cfg.show_contours:
                self._draw_contours(canvas, result, cfg)
            if cfg.show_bboxes:
                self._draw_bboxes(canvas, result, cfg)
            if cfg.show_object_labels or cfg.show_dimension_labels:
                self._draw_labels(canvas, result, cfg)

        if cfg.show_count:
            self._draw_count(canvas, result, cfg)

        self._frames_annotated += 1
        logger.debug(
            "draw #%d: %d objects annotated",
            self._frames_annotated,
            result.object_count,
        )
        return canvas

    def draw_object(
        self,
        canvas: np.ndarray,
        obj: DetectedObject,
        config: Optional[DetectionConfig] = None,
    ) -> None:
        """
        Draw a single detected object onto *canvas* in place.

        Convenience method for incremental rendering; most callers
        should use ``draw`` instead.
        """
        cfg = config if config is not None else self._config

        if cfg.show_contours:
            cv2.drawContours(
                canvas,
                [obj.contour],
                -1,
                color=cfg.contour_color,
                thickness=cfg.contour_thickness,
            )
        if cfg.show_bboxes:
            (x, y), (x2, y2) = obj.bbox.as_int_tuple()
            cv2.rectangle(
                canvas,
                (x, y),
                (x2, y2),
                color=cfg.bbox_color,
                thickness=cfg.bbox_thickness,
            )
        if cfg.show_object_labels or cfg.show_dimension_labels:
            lines = []
            if cfg.show_object_labels:
                lines.append(
                    cfg.object_label_template.format(object_id=obj.object_id)
                )
            if cfg.show_dimension_labels:
                lines.append(
                    cfg.dimension_label_template.format(
                        width=obj.bbox.width, height=obj.bbox.height
                    )
                )
            y0 = obj.bbox.y - _LABEL_LINE_OFFSET * len(lines) + 2
            for i, text in enumerate(lines):
                cv2.putText(
                    canvas,
                    text,
                    org=(max(obj.bbox.x, 0), max(y0 + i * _LABEL_LINE_OFFSET, 0)),
                    fontFace=_LABEL_FONT,
                    fontScale=cfg.font_scale,
                    color=cfg.label_color,
                    thickness=cfg.font_thickness,
                    lineType=cv2.LINE_AA,
                )

    def save(
        self,
        annotated: np.ndarray,
        filename: str,
        save_dir: Optional[Path] = None,
    ) -> Path:
        """
        Save an annotated image to disk.

        Returns
        -------
        Path
            The path the image was written to.
        """
        target_dir = Path(save_dir) if save_dir is not None else (
            Path(__file__).resolve().parent.parent.parent
            / "results" / "images"
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / filename
        if not cv2.imwrite(str(path), annotated):
            raise DetectionVisualizationError(
                f"Failed to write annotated image to {path}."
            )
        logger.debug("Annotated image saved to %s", path)
        return path

    # ------------------------------------------------------------------
    # Internal drawing helpers
    # ------------------------------------------------------------------

    def _draw_contours(
        self,
        canvas: np.ndarray,
        result: DetectionResult,
        cfg: DetectionConfig,
    ) -> None:
        """Draw every accepted contour outline."""
        contours = list(result.iter_contours())
        if not contours:
            return
        cv2.drawContours(
            canvas,
            contours,
            -1,                                   # all contours
            color=cfg.contour_color,
            thickness=cfg.contour_thickness,
        )

    def _draw_bboxes(
        self,
        canvas: np.ndarray,
        result: DetectionResult,
        cfg: DetectionConfig,
    ) -> None:
        """Draw a rectangle around every accepted object."""
        for obj in result.objects:
            (x, y), (x2, y2) = obj.bbox.as_int_tuple()
            cv2.rectangle(
                canvas,
                (x, y),
                (x2, y2),
                color=cfg.bbox_color,
                thickness=cfg.bbox_thickness,
            )

    def _draw_labels(
        self,
        canvas: np.ndarray,
        result: DetectionResult,
        cfg: DetectionConfig,
    ) -> None:
        """Draw object IDs and pixel dimensions above each bounding box."""
        for obj in result.objects:
            lines = []

            if cfg.show_object_labels:
                lines.append(
                    cfg.object_label_template.format(object_id=obj.object_id)
                )
            if cfg.show_dimension_labels:
                lines.append(
                    cfg.dimension_label_template.format(
                        width=obj.bbox.width, height=obj.bbox.height
                    )
                )

            if not lines:
                continue

            # Start above the top edge of the bounding box
            x = obj.bbox.x
            y = obj.bbox.y - _LABEL_LINE_OFFSET * len(lines) + 2

            for i, text in enumerate(lines):
                text_pos = (max(x, 0), max(y + i * _LABEL_LINE_OFFSET, 0))
                cv2.putText(
                    canvas,
                    text,
                    org=text_pos,
                    fontFace=_LABEL_FONT,
                    fontScale=cfg.font_scale,
                    color=cfg.label_color,
                    thickness=cfg.font_thickness,
                    lineType=cv2.LINE_AA,
                )

    def _draw_count(
        self,
        canvas: np.ndarray,
        result: DetectionResult,
        cfg: DetectionConfig,
    ) -> None:
        """Draw the total detected-object count in the top-left corner."""
        text = cfg.count_label_template.format(count=result.object_count)
        cv2.putText(
            canvas,
            text,
            org=(_COUNT_MARGIN, _COUNT_MARGIN + 18),
            fontFace=_LABEL_FONT,
            fontScale=cfg.font_scale,
            color=cfg.count_color,
            thickness=cfg.font_thickness,
            lineType=cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_info(self) -> dict:
        """Return runtime statistics for the visualizer."""
        return {"frames_annotated": self._frames_annotated}

    def __repr__(self) -> str:
        return (
            f"DetectionVisualizer("
            f"frames_annotated={self._frames_annotated})"
        )
