"""
calibration.calibration_visualizer
-----------------------------------
OpenCV-based visualization overlays for the Phase 6 calibration
subsystem.

The visualizer is strictly a *renderer*: it never performs
calibration calculations and never modifies original images (all
drawing happens on copies).

Rendered elements (each independently toggleable via
CalibrationConfig):

- Reference points                 (``show_points``)
- Calibration point labels         (``show_labels``)
- Selected planar region polygon   (``show_region``)
- Calibration status banner        (``show_status``)
- Reprojection-error information   (part of the status banner)
- Perspective-corrected side view  (``draw_corrected``)

Valid and invalid calibration states are visually distinguished by
colour.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.calibration.calibration_config import CalibrationConfig
from src.calibration.calibration_profile import CalibrationProfile
from src.calibration.exceptions import CalibrationVisualizationError
from src.calibration.calibration_validator import as_point_array
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

_LABEL_FONT: int = cv2.FONT_HERSHEY_SIMPLEX
_BANNER_MARGIN: int = 10
_BANNER_PADDING: int = 5
_TEXT_ROW_HEIGHT: int = 20


def _validate_image(image: object) -> np.ndarray:
    """Raise CalibrationVisualizationError when *image* is unusable."""
    if image is None:
        raise CalibrationVisualizationError("Image must not be None.")
    if not isinstance(image, np.ndarray):
        raise CalibrationVisualizationError(
            f"Image must be a numpy.ndarray, got {type(image).__name__}."
        )
    if image.size == 0:
        raise CalibrationVisualizationError("Image is empty (zero elements).")
    if image.ndim not in (2, 3):
        raise CalibrationVisualizationError(
            f"Image must be 2-D or 3-D, got {image.ndim}-D."
        )
    return image


def _ensure_color(image: np.ndarray) -> np.ndarray:
    """Convert a grayscale image to BGR so coloured overlays are visible."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


class CalibrationVisualizer:
    """
    Renders calibration overlays and status information on copies of
    input images.
    """

    def __init__(self, config: Optional[CalibrationConfig] = None) -> None:
        self._config = config if config is not None else CalibrationConfig()

    # ------------------------------------------------------------------
    # Point overlays
    # ------------------------------------------------------------------

    def draw_points(
        self,
        image: np.ndarray,
        points: object,
        labels: Optional[Sequence[str]] = None,
        copy: bool = True,
    ) -> np.ndarray:
        """
        Draw reference points (and optional per-point labels) on a
        copy of *image*.

        Parameters
        ----------
        image : np.ndarray
            Source image (never modified).
        points : array-like (N, 2)
            Pixel coordinates ``(x, y)``.
        labels : sequence of str, optional
            One label per point (e.g. ``"P1 (0, 0)"``).
        copy : bool
            When False, draw on the supplied array (caller-owned).

        Returns
        -------
        np.ndarray
            Annotated BGR image.

        Raises
        ------
        CalibrationVisualizationError
            On invalid images or points.
        """
        _validate_image(image)
        try:
            arr = as_point_array(points, "points")
        except Exception as exc:
            raise CalibrationVisualizationError(str(exc)) from exc

        canvas = _ensure_color(image.copy() if copy else image)

        for idx, (x, y) in enumerate(arr):
            center = (int(round(x)), int(round(y)))
            cv2.circle(
                canvas, center, self._config.point_radius,
                self._config.point_color, -1,
            )
            if self._config.show_labels:
                label = (
                    labels[idx] if labels is not None and idx < len(labels)
                    else f"P{idx + 1}"
                )
                cv2.putText(
                    canvas, label,
                    (center[0] + self._config.point_radius + 4, center[1]),
                    _LABEL_FONT, self._config.font_scale,
                    self._config.label_color, self._config.font_thickness,
                    cv2.LINE_AA,
                )
        return canvas

    def draw_reference_line(
        self,
        image: np.ndarray,
        start: Sequence[float],
        end: Sequence[float],
        label: Optional[str] = None,
        copy: bool = True,
    ) -> np.ndarray:
        """
        Draw a reference measurement line (e.g. across the reference
        object) on a copy of *image*.
        """
        _validate_image(image)
        try:
            start_pt = as_point_array(start, "start").reshape(2)
            end_pt = as_point_array(end, "end").reshape(2)
        except Exception as exc:
            raise CalibrationVisualizationError(str(exc)) from exc

        canvas = _ensure_color(image.copy() if copy else image)
        pt1 = (int(round(start_pt[0])), int(round(start_pt[1])))
        pt2 = (int(round(end_pt[0])), int(round(end_pt[1])))
        cv2.line(
            canvas, pt1, pt2, self._config.line_color,
            self._config.line_thickness, cv2.LINE_AA,
        )
        if label is not None and self._config.show_labels:
            mid = ((pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2)
            cv2.putText(
                canvas, label, (mid[0], mid[1] - 6),
                _LABEL_FONT, self._config.font_scale,
                self._config.label_color, self._config.font_thickness,
                cv2.LINE_AA,
            )
        return canvas

    # ------------------------------------------------------------------
    # Region overlay
    # ------------------------------------------------------------------

    def draw_region(
        self,
        image: np.ndarray,
        corner_points: object,
        copy: bool = True,
    ) -> np.ndarray:
        """
        Highlight the selected planar region by connecting the
        (closed) polygon of *corner_points*.
        """
        _validate_image(image)
        try:
            arr = as_point_array(corner_points, "corner_points")
        except Exception as exc:
            raise CalibrationVisualizationError(str(exc)) from exc

        canvas = _ensure_color(image.copy() if copy else image)
        polygon = arr.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            canvas, [polygon], isClosed=True,
            color=self._config.region_color,
            thickness=self._config.line_thickness,
        )
        return canvas

    # ------------------------------------------------------------------
    # Status overlay
    # ------------------------------------------------------------------

    def draw_status(
        self,
        image: np.ndarray,
        profile: CalibrationProfile,
        extra_lines: Optional[List[str]] = None,
        copy: bool = True,
    ) -> np.ndarray:
        """
        Draw a status banner summarizing the calibration state of
        *profile*, including reprojection error when available.

        The banner colour distinguishes valid (green) from invalid
        (red) calibrations.
        """
        _validate_image(image)
        canvas = _ensure_color(image.copy() if copy else image)

        status_text = (
            f"CALIBRATION: {profile.method.value.upper()} | "
            f"STATUS: {profile.status.value}"
        )
        lines: List[str] = [status_text]

        if profile.is_scale and profile.pixels_per_unit is not None:
            lines.append(
                f"Scale: {profile.pixels_per_unit:.2f} px/{profile.unit}"
            )
        if profile.is_perspective:
            error = profile.validation.metrics.get("reprojection_error")
            if error is not None:
                lines.append(f"Reprojection error: {float(error):.4f}")
            if profile.plane_size is not None:
                lines.append(
                    f"Plane: {profile.plane_size[0]}x{profile.plane_size[1]} px"
                )
        if profile.validation.errors:
            lines.append(f"Errors: {'; '.join(profile.validation.errors[:2])}")
        if extra_lines:
            lines.extend(extra_lines)

        colour = (
            self._config.status_color_valid
            if (profile.is_usable or profile.status.value == "valid")
            else self._config.status_color_invalid
        )

        # Banner background
        y = _BANNER_MARGIN
        longest = max(len(s) for s in lines)
        approx_width = int(longest * 6.5) + 2 * _BANNER_PADDING
        height = len(lines) * _TEXT_ROW_HEIGHT + 2 * _BANNER_PADDING
        cv2.rectangle(canvas, (_BANNER_MARGIN, y), (_BANNER_MARGIN + approx_width, y + height), (0, 0, 0), -1)
        cv2.rectangle(
            canvas,
            (_BANNER_MARGIN, y),
            (_BANNER_MARGIN + approx_width, y + height),
            colour,
            self._config.line_thickness,
        )

        for i, text in enumerate(lines):
            cv2.putText(
                canvas, text,
                (_BANNER_MARGIN + _BANNER_PADDING,
                 y + _BANNER_PADDING + (i + 1) * _TEXT_ROW_HEIGHT - 6),
                _LABEL_FONT, self._config.font_scale,
                colour, self._config.font_thickness, cv2.LINE_AA,
            )
        return canvas

    # ------------------------------------------------------------------
    # Corrected-output helper
    # ------------------------------------------------------------------

    def draw_corrected(
        self,
        corrected_image: np.ndarray,
        profile: CalibrationProfile,
    ) -> np.ndarray:
        """
        Render a status banner on an already-corrected plane image.

        This exists so the corrected output can be displayed with its
        calibration context without re-running any computation.
        """
        return self.draw_status(corrected_image, profile)
