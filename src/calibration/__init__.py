"""
calibration subpackage
-----------------------
Phase 6: Camera Calibration and Perspective Correction.

This package establishes the relationship between image coordinates
(pixels) and real-world coordinates (physical units) through two
complementary approaches:

Approach A — Scale Calibration
    Derives a pixels-per-unit factor from one known reference object.
    Accurate only on a planar, normally-viewed surface.

Approach B — Perspective Calibration
    Uses four or more planar point correspondences to compute a
    homography (``cv2.findHomography``) and optionally corrects
    perspective distortion via ``cv2.warpPerspective``.  Valid only
    for objects lying on the calibrated plane.

Exported names
--------------
Exceptions
    CalibrationError
    CalibrationConfigError
    InvalidScaleError
    HomographyError
    PerspectiveCorrectionError
    CoordinateTransformError
    CalibrationValidationError
    ProfileError
    ProfileValidationError
    ProfileStorageError
    ProfileNotFoundError
    CalibrationVisualizationError

Configuration
    CalibrationConfig

Scale calibration
    ScaleCalibrator
    ScaleCalibrationResult

Homography
    HomographyCalculator
    HomographyResult

Perspective correction
    PerspectiveCorrector

Coordinate transformation
    CoordinateTransformer

Validation
    CalibrationValidator (module-level functions in calibration_validator)
    ValidationResult

Profile model
    CalibrationProfile
    CalibrationMethod
    CalibrationStatus

Profile management
    CalibrationManager

Engine (unified API)
    CalibrationEngine

Visualization
    CalibrationVisualizer

Typical usage
-------------
    from src.calibration import CalibrationEngine

    engine = CalibrationEngine()

    # Scale calibration
    profile = engine.calibrate_scale(
        known_length=10.0, pixel_length=500.0, unit="cm"
    )
    engine.save_and_activate(profile)

    # Perspective calibration
    profile = engine.calibrate_perspective(
        image_points=img_pts, real_world_points=rw_pts
    )
    engine.save_and_activate(profile)
"""

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
from src.calibration.exceptions import (
    CalibrationError,
    CalibrationConfigError,
    InvalidScaleError,
    HomographyError,
    PerspectiveCorrectionError,
    CoordinateTransformError,
    CalibrationValidationError,
    ProfileError,
    ProfileValidationError,
    ProfileStorageError,
    ProfileNotFoundError,
    CalibrationVisualizationError,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
from src.calibration.calibration_config import (
    CalibrationConfig,
    UNIT_TO_MM,
    supported_units,
    convert_length,
)

# ---------------------------------------------------------------------------
# Scale calibration
# ---------------------------------------------------------------------------
from src.calibration.scale_calibrator import (
    ScaleCalibrator,
    ScaleCalibrationResult,
)

# ---------------------------------------------------------------------------
# Homography
# ---------------------------------------------------------------------------
from src.calibration.homography_calculator import (
    HomographyCalculator,
    HomographyResult,
)

# ---------------------------------------------------------------------------
# Perspective correction
# ---------------------------------------------------------------------------
from src.calibration.perspective_corrector import PerspectiveCorrector

# ---------------------------------------------------------------------------
# Coordinate transformation
# ---------------------------------------------------------------------------
from src.calibration.coordinate_transformer import CoordinateTransformer

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
from src.calibration.calibration_validator import (
    ValidationResult,
    validate_point_set,
    validate_point_correspondences,
    validate_homography_matrix,
    validate_reference_dimensions,
    validate_scale_value,
    validate_output_dimensions,
    compute_reprojection_error,
    as_point_array,
)

# ---------------------------------------------------------------------------
# Profile model
# ---------------------------------------------------------------------------
from src.calibration.calibration_profile import (
    CalibrationProfile,
    CalibrationMethod,
    CalibrationStatus,
)

# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------
from src.calibration.calibration_manager import CalibrationManager

# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
from src.calibration.calibration_engine import CalibrationEngine

# ---------------------------------------------------------------------------
# Visualizer
# ---------------------------------------------------------------------------
from src.calibration.calibration_visualizer import CalibrationVisualizer


__all__ = [
    # Exceptions
    "CalibrationError",
    "CalibrationConfigError",
    "InvalidScaleError",
    "HomographyError",
    "PerspectiveCorrectionError",
    "CoordinateTransformError",
    "CalibrationValidationError",
    "ProfileError",
    "ProfileValidationError",
    "ProfileStorageError",
    "ProfileNotFoundError",
    "CalibrationVisualizationError",
    # Config
    "CalibrationConfig",
    "UNIT_TO_MM",
    "supported_units",
    "convert_length",
    # Scale
    "ScaleCalibrator",
    "ScaleCalibrationResult",
    # Homography
    "HomographyCalculator",
    "HomographyResult",
    # Perspective
    "PerspectiveCorrector",
    # Transform
    "CoordinateTransformer",
    # Validation
    "ValidationResult",
    "validate_point_set",
    "validate_point_correspondences",
    "validate_homography_matrix",
    "validate_reference_dimensions",
    "validate_scale_value",
    "validate_output_dimensions",
    "compute_reprojection_error",
    "as_point_array",
    # Profile
    "CalibrationProfile",
    "CalibrationMethod",
    "CalibrationStatus",
    # Manager
    "CalibrationManager",
    # Engine
    "CalibrationEngine",
    # Visualizer
    "CalibrationVisualizer",
]
