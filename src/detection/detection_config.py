"""
detection.detection_config
---------------------------
Centralised, validated configuration for the contour-based object
detection pipeline (Phase 5).

DetectionConfig holds every tuneable parameter for the detection engine
and enforces domain constraints at construction time.  No detection
module should embed magic numbers; all defaults and limits live here.

Configuration groups
--------------------
- Contour extraction : retrieval mode, approximation method.
- Filtering          : contour area limits, bounding-box dimension
                       limits, aspect-ratio limits.
- Drawing            : colours, thicknesses, and display labels.

Usage
-----
    from src.detection.detection_config import DetectionConfig

    # Default configuration
    cfg = DetectionConfig()

    # Custom configuration - keep only medium-sized blobs
    cfg = DetectionConfig(
        min_contour_area=200.0,
        max_contour_area=50000.0,
        min_bbox_width=10,
        min_bbox_height=10,
        min_aspect_ratio=0.2,
        max_aspect_ratio=5.0,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import cv2
import numpy as np

from src.detection.exceptions import DetectionConfigError


# ---------------------------------------------------------------------------
# Module-level defaults - single source of truth for all detection magic
# numbers throughout the package.
# ---------------------------------------------------------------------------

# --- Contour extraction ----------------------------------------------------
DEFAULT_RETRIEVAL_MODE: int = cv2.RETR_EXTERNAL
DEFAULT_APPROX_METHOD: int = cv2.CHAIN_APPROX_SIMPLE

# Valid retrieval modes supported by the extractor
VALID_RETRIEVAL_MODES: Tuple[int, ...] = (
    cv2.RETR_EXTERNAL,
    cv2.RETR_LIST,
    cv2.RETR_CCOMP,
    cv2.RETR_TREE,
)

# Valid contour approximation methods
VALID_APPROX_METHODS: Tuple[int, ...] = (
    cv2.CHAIN_APPROX_NONE,
    cv2.CHAIN_APPROX_SIMPLE,
    cv2.CHAIN_APPROX_TC89_L1,
    cv2.CHAIN_APPROX_TC89_KCOS,
)

# --- Contour filtering -------------------------------------------------------
DEFAULT_MIN_CONTOUR_AREA: float = 100.0
DEFAULT_MAX_CONTOUR_AREA: float = 250000.0

# --- Bounding-box dimension limits ------------------------------------------
DEFAULT_MIN_BBOX_WIDTH: int = 5
DEFAULT_MAX_BBOX_WIDTH: int = 4096
DEFAULT_MIN_BBOX_HEIGHT: int = 5
DEFAULT_MAX_BBOX_HEIGHT: int = 4096

# --- Aspect-ratio limits -----------------------------------------------------
DEFAULT_MIN_ASPECT_RATIO: float = 0.05
DEFAULT_MAX_ASPECT_RATIO: float = 20.0

# --- Drawing defaults ----------------------------------------------------------
DEFAULT_BBOX_COLOR: Tuple[int, int, int] = (0, 255, 0)      # BGR green
DEFAULT_CONTOUR_COLOR: Tuple[int, int, int] = (255, 0, 0)   # BGR blue
DEFAULT_LABEL_COLOR: Tuple[int, int, int] = (0, 255, 255)   # BGR yellow
DEFAULT_COUNT_COLOR: Tuple[int, int, int] = (0, 165, 255)   # BGR orange
DEFAULT_BBOX_THICKNESS: int = 2
DEFAULT_CONTOUR_THICKNESS: int = 2
DEFAULT_FONT_SCALE: float = 0.5
DEFAULT_FONT_THICKNESS: int = 1

# --- Display labels ------------------------------------------------------------
DEFAULT_OBJECT_LABEL_TEMPLATE: str = "ID {object_id}"
DEFAULT_DIMENSION_LABEL_TEMPLATE: str = "{width}x{height} px"
DEFAULT_COUNT_LABEL_TEMPLATE: str = "Detected: {count} objects"


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class DetectionConfig:
    """
    Validated configuration for a contour-detection run.

    Parameters
    ----------
    Contour extraction
    ------------------
    retrieval_mode : int
        OpenCV contour retrieval mode constant.  Default:
        ``cv2.RETR_EXTERNAL`` (external contours only).
    approx_method : int
        OpenCV contour approximation method.  Default:
        ``cv2.CHAIN_APPROX_SIMPLE`` (compresses horizontal,
        vertical, and diagonal segments).

    Contour filtering
    -----------------
    min_contour_area : float
        Minimum contour area in pixels.  Contours below this are
        treated as noise.  Default: ``100.0``.
    max_contour_area : float
        Maximum contour area in pixels.  Default: ``250000.0``.
    min_bbox_width : int
        Minimum accepted bounding-box width in pixels.
        Default: ``5``.
    max_bbox_width : int
        Maximum accepted bounding-box width in pixels.
        Default: ``4096``.
    min_bbox_height : int
        Minimum accepted bounding-box height in pixels.
        Default: ``5``.
    max_bbox_height : int
        Maximum accepted bounding-box height in pixels.
        Default: ``4096``.
    min_aspect_ratio : float
        Minimum bounding-box aspect ratio (width / height).
        Default: ``0.05``.
    max_aspect_ratio : float
        Maximum bounding-box aspect ratio (width / height).
        Default: ``20.0``.

    Drawing / visualization
    -----------------------
    bbox_color : tuple
        BGR colour for bounding rectangles.  Default: green.
    contour_color : tuple
        BGR colour for contour outlines.  Default: blue.
    label_color : tuple
        BGR colour for object and dimension labels.  Default: yellow.
    count_color : tuple
        BGR colour for the detection-count banner.  Default: orange.
    bbox_thickness : int
        Bounding-rectangle line thickness in pixels.  Default: ``2``.
    contour_thickness : int
        Contour line thickness in pixels.  Default: ``2``.
    font_scale : float
        Text font scale for all labels.  Default: ``0.5``.
    font_thickness : int
        Text stroke thickness for all labels.  Default: ``1``.
    show_contours : bool
        Draw accepted contour outlines.  Default: ``True``.
    show_bboxes : bool
        Draw bounding rectangles.  Default: ``True``.
    show_object_labels : bool
        Draw object IDs.  Default: ``True``.
    show_dimension_labels : bool
        Draw bounding-box width x height in pixels.  Default: ``True``.
    show_count : bool
        Draw the total detected-object count.  Default: ``True``.

    Display label templates
    -----------------------
    object_label_template : str
        Template for per-object labels.  Must contain
        ``{object_id}``.
    dimension_label_template : str
        Template for dimension labels.  Must contain
        ``{width}`` and ``{height}``.
    count_label_template : str
        Template for the count banner.  Must contain ``{count}``.
    """

    # --- Contour extraction -------------------------------------------
    retrieval_mode: int = field(default_factory=lambda: DEFAULT_RETRIEVAL_MODE)
    approx_method: int = field(default_factory=lambda: DEFAULT_APPROX_METHOD)

    # --- Contour filtering ---------------------------------------------
    min_contour_area: float = DEFAULT_MIN_CONTOUR_AREA
    max_contour_area: float = DEFAULT_MAX_CONTOUR_AREA

    # --- Bounding-box dimension limits ----------------------------------
    min_bbox_width: int = DEFAULT_MIN_BBOX_WIDTH
    max_bbox_width: int = DEFAULT_MAX_BBOX_WIDTH
    min_bbox_height: int = DEFAULT_MIN_BBOX_HEIGHT
    max_bbox_height: int = DEFAULT_MAX_BBOX_HEIGHT

    # --- Aspect-ratio limits ---------------------------------------------
    min_aspect_ratio: float = DEFAULT_MIN_ASPECT_RATIO
    max_aspect_ratio: float = DEFAULT_MAX_ASPECT_RATIO

    # --- Drawing / visualization ------------------------------------------
    bbox_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_BBOX_COLOR
    )
    contour_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_CONTOUR_COLOR
    )
    label_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_LABEL_COLOR
    )
    count_color: Tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_COUNT_COLOR
    )
    bbox_thickness: int = DEFAULT_BBOX_THICKNESS
    contour_thickness: int = DEFAULT_CONTOUR_THICKNESS
    font_scale: float = DEFAULT_FONT_SCALE
    font_thickness: int = DEFAULT_FONT_THICKNESS

    show_contours: bool = True
    show_bboxes: bool = True
    show_object_labels: bool = True
    show_dimension_labels: bool = True
    show_count: bool = True

    # --- Display label templates ------------------------------------------
    object_label_template: str = DEFAULT_OBJECT_LABEL_TEMPLATE
    dimension_label_template: str = DEFAULT_DIMENSION_LABEL_TEMPLATE
    count_label_template: str = DEFAULT_COUNT_LABEL_TEMPLATE

    # ------------------------------------------------------------------
    # Post-init validation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        """Validate all fields immediately after construction."""
        self._validate_extraction_params()
        self._validate_filter_params()
        self._validate_drawing_params()
        self._validate_label_templates()

    # ------------------------------------------------------------------
    # Private validators
    # ------------------------------------------------------------------

    def _validate_extraction_params(self) -> None:
        """Validate contour extraction mode constants."""
        if self.retrieval_mode not in VALID_RETRIEVAL_MODES:
            raise DetectionConfigError(
                f"retrieval_mode {self.retrieval_mode} is not a valid OpenCV "
                f"retrieval mode constant.  Valid: RETR_EXTERNAL="
                f"{cv2.RETR_EXTERNAL}, RETR_LIST={cv2.RETR_LIST}, "
                f"RETR_CCOMP={cv2.RETR_CCOMP}, RETR_TREE={cv2.RETR_TREE}."
            )
        if self.approx_method not in VALID_APPROX_METHODS:
            raise DetectionConfigError(
                f"approx_method {self.approx_method} is not a valid OpenCV "
                f"contour approximation method.  Valid: "
                f"{VALID_APPROX_METHODS}."
            )

    def _validate_filter_params(self) -> None:
        """Validate area, dimension, and aspect-ratio limits."""
        if self.min_contour_area < 0:
            raise DetectionConfigError(
                f"min_contour_area must be >= 0, got {self.min_contour_area}."
            )
        if self.max_contour_area < self.min_contour_area:
            raise DetectionConfigError(
                f"max_contour_area ({self.max_contour_area}) must be >= "
                f"min_contour_area ({self.min_contour_area})."
            )

        for name, value in (
            ("min_bbox_width", self.min_bbox_width),
            ("max_bbox_width", self.max_bbox_width),
            ("min_bbox_height", self.min_bbox_height),
            ("max_bbox_height", self.max_bbox_height),
        ):
            if value < 1:
                raise DetectionConfigError(
                    f"{name} must be >= 1, got {value}."
                )

        if self.max_bbox_width < self.min_bbox_width:
            raise DetectionConfigError(
                f"max_bbox_width ({self.max_bbox_width}) must be >= "
                f"min_bbox_width ({self.min_bbox_width})."
            )
        if self.max_bbox_height < self.min_bbox_height:
            raise DetectionConfigError(
                f"max_bbox_height ({self.max_bbox_height}) must be >= "
                f"min_bbox_height ({self.min_bbox_height})."
            )

        if self.min_aspect_ratio <= 0:
            raise DetectionConfigError(
                f"min_aspect_ratio must be > 0, got {self.min_aspect_ratio}."
            )
        if self.max_aspect_ratio < self.min_aspect_ratio:
            raise DetectionConfigError(
                f"max_aspect_ratio ({self.max_aspect_ratio}) must be >= "
                f"min_aspect_ratio ({self.min_aspect_ratio})."
            )

    def _validate_drawing_params(self) -> None:
        """Validate colour and thickness parameters."""
        for name, colour in (
            ("bbox_color", self.bbox_color),
            ("contour_color", self.contour_color),
            ("label_color", self.label_color),
            ("count_color", self.count_color),
        ):
            if (
                not isinstance(colour, (tuple, list, np.ndarray))
                or len(colour) != 3
            ):
                raise DetectionConfigError(
                    f"{name} must be a 3-element BGR colour, got {colour!r}."
                )
        if self.bbox_thickness < 1:
            raise DetectionConfigError(
                f"bbox_thickness must be >= 1, got {self.bbox_thickness}."
            )
        if self.contour_thickness < 1:
            raise DetectionConfigError(
                f"contour_thickness must be >= 1, got {self.contour_thickness}."
            )
        if self.font_scale <= 0:
            raise DetectionConfigError(
                f"font_scale must be > 0, got {self.font_scale}."
            )
        if self.font_thickness < 1:
            raise DetectionConfigError(
                f"font_thickness must be >= 1, got {self.font_thickness}."
            )

    def _validate_label_templates(self) -> None:
        """Validate that label templates contain the required fields."""
        if "{object_id}" not in self.object_label_template:
            raise DetectionConfigError(
                "object_label_template must contain the '{object_id}' "
                "placeholder."
            )
        if "{width}" not in self.dimension_label_template or (
            "{height}" not in self.dimension_label_template
        ):
            raise DetectionConfigError(
                "dimension_label_template must contain both '{width}' and "
                "'{height}' placeholders."
            )
        if "{count}" not in self.count_label_template:
            raise DetectionConfigError(
                "count_label_template must contain the '{count}' placeholder."
            )

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def as_dict(self) -> dict:
        """Return all configuration fields as a plain dictionary."""
        return {
            # Extraction
            "retrieval_mode": self.retrieval_mode,
            "approx_method": self.approx_method,
            # Filtering
            "min_contour_area": self.min_contour_area,
            "max_contour_area": self.max_contour_area,
            "min_bbox_width": self.min_bbox_width,
            "max_bbox_width": self.max_bbox_width,
            "min_bbox_height": self.min_bbox_height,
            "max_bbox_height": self.max_bbox_height,
            "min_aspect_ratio": self.min_aspect_ratio,
            "max_aspect_ratio": self.max_aspect_ratio,
            # Drawing
            "bbox_color": tuple(self.bbox_color),
            "contour_color": tuple(self.contour_color),
            "label_color": tuple(self.label_color),
            "count_color": tuple(self.count_color),
            "bbox_thickness": self.bbox_thickness,
            "contour_thickness": self.contour_thickness,
            "font_scale": self.font_scale,
            "font_thickness": self.font_thickness,
            # Display toggles
            "show_contours": self.show_contours,
            "show_bboxes": self.show_bboxes,
            "show_object_labels": self.show_object_labels,
            "show_dimension_labels": self.show_dimension_labels,
            "show_count": self.show_count,
            # Label templates
            "object_label_template": self.object_label_template,
            "dimension_label_template": self.dimension_label_template,
            "count_label_template": self.count_label_template,
        }

    def __repr__(self) -> str:
        return (
            f"DetectionConfig("
            f"retrieval={self.retrieval_mode}, "
            f"area=[{self.min_contour_area}, {self.max_contour_area}], "
            f"bbox=({self.min_bbox_width}..{self.max_bbox_width} x "
            f"{self.min_bbox_height}..{self.max_bbox_height}), "
            f"aspect=[{self.min_aspect_ratio}, {self.max_aspect_ratio}])"
        )
