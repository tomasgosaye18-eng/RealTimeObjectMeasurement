"""
measurement.measurement_config
------------------------------
Centralised, validated configuration for the Phase 7 measurement
subsystem.

MeasurementConfig holds every tuneable parameter of the measurement
engine and enforces domain constraints at construction time.  No
measurement module embeds magic numbers; all defaults live here or
in the shared application settings (``config.settings``).

Configuration groups
--------------------
- Units          : default length and area units for results.
- Method         : preferred measurement method (auto / scale /
                   perspective).
- Precision      : number of decimals used for displayed values.
- Size limits    : minimum acceptable physical object size.
- Validation     : transformation tolerance, validation on/off.
- Result policy  : whether failed measurements are included in the
                   final result.
- Drawing        : colours and typography for the visualizer.

Usage
-----
    from src.measurement import MeasurementConfig

    cfg = MeasurementConfig(default_length_unit="cm",
                            default_area_unit="cm2",
                            include_failed_measurements=True)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

from src.measurement.exceptions import MeasurementConfigError
from src.measurement.measurement_converter import (
    AREA_UNITS,
    LENGTH_UNITS,
)


# ---------------------------------------------------------------------------
# Method names
# ---------------------------------------------------------------------------

METHOD_AUTO = "auto"
METHOD_SCALE = "scale"
METHOD_PERSPECTIVE = "perspective"

SUPPORTED_METHODS: Tuple[str, ...] = (
    METHOD_AUTO,
    METHOD_SCALE,
    METHOD_PERSPECTIVE,
)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_LENGTH_UNIT: str = "cm"
DEFAULT_AREA_UNIT: str = "cm2"
DEFAULT_PRECISION: int = 2
DEFAULT_MIN_OBJECT_SIZE: float = 0.0
DEFAULT_COORDINATE_TOLERANCE: float = 1e-3
DEFAULT_INCLUDE_FAILED: bool = True
DEFAULT_VALIDATION_ENABLED: bool = True

# Drawing defaults (BGR)
DEFAULT_BOX_COLOR: Tuple[int, int, int] = (0, 255, 0)          # green
DEFAULT_LABEL_COLOR: Tuple[int, int, int] = (255, 255, 255)    # white
DEFAULT_FAILED_COLOR: Tuple[int, int, int] = (0, 0, 255)        # red
DEFAULT_LABEL_BG_COLOR: Tuple[int, int, int] = (0, 0, 0)        # black
DEFAULT_FONT_SCALE: float = 0.5
DEFAULT_FONT_THICKNESS: int = 1
DEFAULT_LINE_THICKNESS: int = 2
DEFAULT_LABEL_MARGIN: int = 5
DEFAULT_MAX_LABEL_WIDTH_RATIO: float = 0.5


@dataclass
class MeasurementConfig:
    """
    Validated configuration for the measurement subsystem.

    Parameters
    ----------
    default_length_unit : str
        Default unit for width, height, and perimeter.  One of
        ``mm``, ``cm``, ``m``, ``in``.  Default: ``"cm"``.
    default_area_unit : str
        Default unit for area.  One of ``mm2``, ``cm2``, ``m2``,
        ``in2``.  Default: ``"cm2"``.
    method : str
        Preferred measurement method.  ``"auto"`` selects the method
        implied by the active calibration profile, ``"scale"`` and
        ``"perspective"`` force a single method.  Default:
        ``"auto"``.
    precision : int
        Number of decimal places used when rounding result values.
        Must be in ``[0, 9]``.  Default: ``2``.
    min_object_size : float
        Minimum acceptable physical size, in default length units.
        Objects smaller than this on both width and height are
        rejected.  ``0.0`` disables the limit.  Must be >= 0.
        Default: ``0.0``.
    coordinate_tolerance : float
        Numerical tolerance used when validating transformed
        coordinates.  Default: ``1e-3``.
    include_failed_measurements : bool
        Whether failed per-object measurements are included (with a
        failed status) in the overall result.  Default: ``True``.
    validation_enabled : bool
        Whether measurement validation runs before and after
        calculations.  Default: ``True``.
    show_object_id, show_dimensions, show_area, show_perimeter,
    show_center, show_units : bool
        Individual label toggles for the visualizer.
    box_color, label_color, failed_color, label_bg_color : tuple
        BGR colours used by the visualizer.
    font_scale, font_thickness, line_thickness, label_margin : int / float
        Typography and geometry of the annotation overlay.
    """

    # --- Units ------------------------------------------------------------
    default_length_unit: str = DEFAULT_LENGTH_UNIT
    default_area_unit: str = DEFAULT_AREA_UNIT

    # --- Method -------------------------------------------------------------
    method: str = METHOD_AUTO

    # --- Precision ------------------------------------------------------------
    precision: int = DEFAULT_PRECISION

    # --- Size limits -------------------------------------------------------
    min_object_size: float = DEFAULT_MIN_OBJECT_SIZE

    # --- Validation --------------------------------------------------------
    coordinate_tolerance: float = DEFAULT_COORDINATE_TOLERANCE
    include_failed_measurements: bool = DEFAULT_INCLUDE_FAILED
    validation_enabled: bool = DEFAULT_VALIDATION_ENABLED

    # --- Drawing (visualizer) ------------------------------------------------
    show_object_id: bool = True
    show_dimensions: bool = True
    show_area: bool = True
    show_perimeter: bool = False
    show_center: bool = False
    show_units: bool = True
    box_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_BOX_COLOR
    )
    label_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_LABEL_COLOR
    )
    failed_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_FAILED_COLOR
    )
    label_bg_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_LABEL_BG_COLOR
    )
    font_scale: float = DEFAULT_FONT_SCALE
    font_thickness: int = DEFAULT_FONT_THICKNESS
    line_thickness: int = DEFAULT_LINE_THICKNESS
    label_margin: int = DEFAULT_LABEL_MARGIN

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        if self.default_length_unit not in LENGTH_UNITS:
            raise MeasurementConfigError(
                f"Unsupported default length unit {self.default_length_unit!r}. "
                f"Supported units: {list(LENGTH_UNITS)}."
            )
        if self.default_area_unit not in AREA_UNITS:
            raise MeasurementConfigError(
                f"Unsupported default area unit {self.default_area_unit!r}. "
                f"Supported units: {list(AREA_UNITS)}."
            )
        if self.method not in SUPPORTED_METHODS:
            raise MeasurementConfigError(
                f"Unsupported measurement method {self.method!r}. "
                f"Supported methods: {list(SUPPORTED_METHODS)}."
            )
        if not isinstance(self.precision, int) or not (0 <= self.precision <= 9):
            raise MeasurementConfigError(
                f"precision must be an integer in [0, 9], got "
                f"{self.precision!r}."
            )
        if self.min_object_size < 0:
            raise MeasurementConfigError(
                f"min_object_size must be >= 0, got {self.min_object_size}."
            )
        if self.coordinate_tolerance <= 0:
            raise MeasurementConfigError(
                f"coordinate_tolerance must be > 0, got "
                f"{self.coordinate_tolerance}."
            )

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def area_unit_superscript(self) -> str:
        """Area unit rendered with a Unicode superscript 2 (e.g. cm²)."""
        return f"{self.default_length_unit}²"

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable view of the configuration."""
        return {
            "default_length_unit": self.default_length_unit,
            "default_area_unit": self.default_area_unit,
            "method": self.method,
            "precision": self.precision,
            "min_object_size": self.min_object_size,
            "coordinate_tolerance": self.coordinate_tolerance,
            "include_failed_measurements": self.include_failed_measurements,
            "validation_enabled": self.validation_enabled,
            "show_object_id": self.show_object_id,
            "show_dimensions": self.show_dimensions,
            "show_area": self.show_area,
            "show_perimeter": self.show_perimeter,
            "show_center": self.show_center,
            "show_units": self.show_units,
        }
