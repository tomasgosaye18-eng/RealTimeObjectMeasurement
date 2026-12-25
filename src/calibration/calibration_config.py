"""
calibration.calibration_config
-------------------------------
Centralised, validated configuration for the Phase 6 calibration and
perspective-correction subsystem.

CalibrationConfig holds every tuneable parameter for the calibration
engine and enforces domain constraints at construction time.  No
calibration module should embed magic numbers; all defaults and limits
live here.

Configuration groups
--------------------
- Units            : supported physical units and conversion factors.
- Scale            : guard-rails for reference-based scale calibration.
- Homography       : estimation method and RANSAC threshold.
- Perspective      : default corrected-plane output dimensions.
- Validation       : duplicate-point tolerance, collinearity area
                     threshold, maximum reprojection error.
- Drawing          : colours, thicknesses, and display labels for the
                     calibration visualizer.

Usage
-----
    from src.calibration.calibration_config import CalibrationConfig

    cfg = CalibrationConfig(unit="cm", ransac_reproj_threshold=3.0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import cv2

from src.calibration.exceptions import CalibrationConfigError

# ---------------------------------------------------------------------------
# Unit system
# ---------------------------------------------------------------------------

# Millimetre-equivalent length of each supported unit.
UNIT_TO_MM: Dict[str, float] = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "in": 25.4,
}

DEFAULT_UNIT: str = "cm"

# ---------------------------------------------------------------------------
# Validation defaults
# ---------------------------------------------------------------------------

# Two points closer together than this (same coordinate space) are
# considered duplicates.
DEFAULT_DUPLICATE_POINT_TOLERANCE: float = 1e-6

# Minimum absolute area (in squared coordinate units) that a triangle
# formed by any three calibration points must exceed for the point set
# to be considered non-collinear.
DEFAULT_MIN_TRIANGLE_AREA: float = 1e-8

# Default maximum acceptable mean reprojection error (in the units of
# the destination coordinate space) for a homography to be valid.
DEFAULT_MAX_REPROJECTION_ERROR: float = 1.0

# ---------------------------------------------------------------------------
# Homography defaults
# ---------------------------------------------------------------------------

DEFAULT_RANSAC_REPROJ_THRESHOLD: float = 3.0
DEFAULT_MIN_INLIERS: int = 4

# ---------------------------------------------------------------------------
# Perspective-correction defaults
# ---------------------------------------------------------------------------

DEFAULT_PLANE_WIDTH: int = 800
DEFAULT_PLANE_HEIGHT: int = 600

# ---------------------------------------------------------------------------
# Drawing defaults (BGR)
# ---------------------------------------------------------------------------

DEFAULT_POINT_COLOR: Tuple[int, int, int] = (0, 0, 255)        # red
DEFAULT_LINE_COLOR: Tuple[int, int, int] = (0, 255, 255)        # yellow
DEFAULT_REGION_COLOR: Tuple[int, int, int] = (255, 0, 255)     # magenta
DEFAULT_STATUS_COLOR_VALID: Tuple[int, int, int] = (0, 255, 0)     # green
DEFAULT_STATUS_COLOR_INVALID: Tuple[int, int, int] = (0, 0, 255)   # red
DEFAULT_LABEL_COLOR: Tuple[int, int, int] = (255, 255, 255)    # white
DEFAULT_POINT_RADIUS: int = 5
DEFAULT_LINE_THICKNESS: int = 2
DEFAULT_FONT_SCALE: float = 0.5
DEFAULT_FONT_THICKNESS: int = 1


def supported_units() -> Tuple[str, ...]:
    """Return the tuple of supported physical unit names."""
    return tuple(UNIT_TO_MM.keys())


def convert_length(value: float, from_unit: str, to_unit: str) -> float:
    """
    Convert a length between any two supported physical units.

    Parameters
    ----------
    value : float
        Length expressed in *from_unit*.
    from_unit, to_unit : str
        Supported unit keys: ``mm``, ``cm``, ``m``, ``in``.

    Returns
    -------
    float
        The same length expressed in *to_unit*.

    Raises
    ------
    CalibrationConfigError
        If either unit name is unsupported.
    """
    for unit in (from_unit, to_unit):
        if unit not in UNIT_TO_MM:
            raise CalibrationConfigError(
                f"Unsupported unit {unit!r}. Supported units: {sorted(UNIT_TO_MM)}."
            )
    mm_value = value * UNIT_TO_MM[from_unit]
    return mm_value / UNIT_TO_MM[to_unit]


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class CalibrationConfig:
    """
    Validated configuration for the calibration subsystem.

    Parameters
    ----------
    unit : str
        Default physical unit for all calibration workflows.
        One of ``mm``, ``cm``, ``m``, ``in``.  Default: ``"cm"``.
    ransac_reproj_threshold : float
        RANSAC reprojection threshold passed to
        ``cv2.findHomography``.  Default: ``3.0``.
    min_correspondences : int
        Minimum number of point correspondences required for a
        homography.  Default: ``4`` (the theoretical minimum).
    min_inliers : int
        Minimum RANSAC inlier count for a valid homography.
        Default: ``4``.
    duplicate_point_tolerance : float
        Distance below which two points are considered duplicates.
        Default: ``1e-6``.
    min_triangle_area : float
        Minimum triangle area for any three points of a set to be
        considered non-collinear.  Default: ``1e-8``.
    max_reprojection_error : float
        Maximum acceptable mean reprojection error (in destination
        units).  Default: ``1.0``.
    plane_width, plane_height : int
        Default output dimensions (pixels) of the perspective-corrected
        plane image.  Defaults: ``800 x 600``.
    point_color, line_color, region_color, label_color : tuple
        BGR colours used by the visualizer.
    status_color_valid, status_color_invalid : tuple
        BGR colours for valid / invalid calibration overlays.
    point_radius, line_thickness : int
        Drawing sizes.
    font_scale, font_thickness : int / float
        Label typography.
    show_points, show_labels, show_region, show_status : bool
        Overlay toggles for the visualizer.
    """

    # --- Units ----------------------------------------------------------
    unit: str = DEFAULT_UNIT

    # --- Homography ------------------------------------------------------
    ransac_reproj_threshold: float = DEFAULT_RANSAC_REPROJ_THRESHOLD
    min_correspondences: int = 4
    min_inliers: int = DEFAULT_MIN_INLIERS
    use_ransac: bool = True

    # --- Validation --------------------------------------------------------
    duplicate_point_tolerance: float = DEFAULT_DUPLICATE_POINT_TOLERANCE
    min_triangle_area: float = DEFAULT_MIN_TRIANGLE_AREA
    max_reprojection_error: float = DEFAULT_MAX_REPROJECTION_ERROR

    # --- Perspective correction ------------------------------------------
    plane_width: int = DEFAULT_PLANE_WIDTH
    plane_height: int = DEFAULT_PLANE_HEIGHT

    # --- Drawing ------------------------------------------------------------
    point_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_POINT_COLOR
    )
    line_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_LINE_COLOR
    )
    region_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_REGION_COLOR
    )
    status_color_valid: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_STATUS_COLOR_VALID
    )
    status_color_invalid: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_STATUS_COLOR_INVALID
    )
    label_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_LABEL_COLOR
    )
    point_radius: int = DEFAULT_POINT_RADIUS
    line_thickness: int = DEFAULT_LINE_THICKNESS
    font_scale: float = DEFAULT_FONT_SCALE
    font_thickness: int = DEFAULT_FONT_THICKNESS

    # --- Overlay toggles ----------------------------------------------------
    show_points: bool = True
    show_labels: bool = True
    show_region: bool = True
    show_status: bool = True

    # ------------------------------------------------------------------
    # Post-init validation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        """Validate all fields immediately after construction."""
        self._validate_unit()
        self._validate_homography_params()
        self._validate_validation_params()
        self._validate_plane_params()
        self._validate_drawing_params()

    def _validate_unit(self) -> None:
        if self.unit not in UNIT_TO_MM:
            raise CalibrationConfigError(
                f"unit {self.unit!r} is not supported. "
                f"Supported units: {sorted(UNIT_TO_MM)}."
            )

    def _validate_homography_params(self) -> None:
        if self.min_correspondences < 4:
            raise CalibrationConfigError(
                f"min_correspondences must be >= 4, got {self.min_correspondences}."
            )
        if self.ransac_reproj_threshold <= 0:
            raise CalibrationConfigError(
                "ransac_reproj_threshold must be > 0, got "
                f"{self.ransac_reproj_threshold}."
            )
        if self.min_inliers < 4:
            raise CalibrationConfigError(
                f"min_inliers must be >= 4, got {self.min_inliers}."
            )

    def _validate_validation_params(self) -> None:
        if self.duplicate_point_tolerance < 0:
            raise CalibrationConfigError(
                "duplicate_point_tolerance must be >= 0, got "
                f"{self.duplicate_point_tolerance}."
            )
        if self.min_triangle_area <= 0:
            raise CalibrationConfigError(
                "min_triangle_area must be > 0, got "
                f"{self.min_triangle_area}."
            )
        if self.max_reprojection_error <= 0:
            raise CalibrationConfigError(
                "max_reprojection_error must be > 0, got "
                f"{self.max_reprojection_error}."
            )

    def _validate_plane_params(self) -> None:
        for name, value in (
            ("plane_width", self.plane_width),
            ("plane_height", self.plane_height),
        ):
            if value < 1:
                raise CalibrationConfigError(f"{name} must be >= 1, got {value}.")

    def _validate_drawing_params(self) -> None:
        for name, colour in (
            ("point_color", self.point_color),
            ("line_color", self.line_color),
            ("region_color", self.region_color),
            ("status_color_valid", self.status_color_valid),
            ("status_color_invalid", self.status_color_invalid),
            ("label_color", self.label_color),
        ):
            if not isinstance(colour, (tuple, list)) or len(colour) != 3:
                raise CalibrationConfigError(
                    f"{name} must be a 3-element BGR colour, got {colour!r}."
                )
        if self.point_radius < 1:
            raise CalibrationConfigError(
                f"point_radius must be >= 1, got {self.point_radius}."
            )
        if self.line_thickness < 1:
            raise CalibrationConfigError(
                f"line_thickness must be >= 1, got {self.line_thickness}."
            )
        if self.font_scale <= 0:
            raise CalibrationConfigError(
                f"font_scale must be > 0, got {self.font_scale}."
            )
        if self.font_thickness < 1:
            raise CalibrationConfigError(
                f"font_thickness must be >= 1, got {self.font_thickness}."
            )

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def as_dict(self) -> dict:
        """Return all configuration fields as a plain dictionary."""
        return {
            "unit": self.unit,
            "ransac_reproj_threshold": self.ransac_reproj_threshold,
            "min_correspondences": self.min_correspondences,
            "min_inliers": self.min_inliers,
            "use_ransac": self.use_ransac,
            "duplicate_point_tolerance": self.duplicate_point_tolerance,
            "min_triangle_area": self.min_triangle_area,
            "max_reprojection_error": self.max_reprojection_error,
            "plane_width": self.plane_width,
            "plane_height": self.plane_height,
        }

    def __repr__(self) -> str:
        return (
            f"CalibrationConfig(unit={self.unit!r}, "
            f"ransac_thr={self.ransac_reproj_threshold}, "
            f"plane={self.plane_width}x{self.plane_height})"
        )
