"""
calibration.calibration_validator
---------------------------------
Structural and geometric validation for the Phase 6 calibration
subsystem.

Every calibration operation funnels its inputs through these checks
before any mathematics is performed.  The module never *fixes* bad
data — it reports problems so callers (or the CalibrationEngine) can
reject the calibration.

Validation responsibilities
----------------------------
- Point-set shape, dtype, and finiteness.
- Minimum number of correspondences.
- Duplicate or nearly-identical points.
- Collinear / geometrically unsuitable point configurations.
- Homography matrix validity (3x3, finite, non-singular).
- Reprojection error computation.
- Positive reference dimensions and scale values.
- Valid output dimensions.

Coordinate convention
---------------------
All point arrays are ``(N, 2)`` NumPy arrays with columns
``(x, y)`` in **pixels** for image points, or in **calibration
plane units** (e.g. mm, cm) for real-world points.  This convention is
shared by every module in the calibration package.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import combinations
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.calibration.calibration_config import CalibrationConfig
from src.calibration.exceptions import CalibrationValidationError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Rank tolerance used when testing point-set collinearity via SVD.
_RANK_TOLERANCE: float = 1e-9


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """
    Outcome of a validation run.

    Attributes
    ----------
    is_valid : bool
        True only when ``errors`` is empty.
    errors : list of str
        Human-readable, non-recoverable problems.
    warnings : list of str
        Human-readable, recoverable concerns.
    metrics : dict
        Numeric measurements produced during validation (e.g.
        reprojection error, inlier count).
    """

    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """True when no errors were recorded."""
        return len(self.errors) == 0

    def add_error(self, message: str) -> None:
        """Record a fatal validation problem."""
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        """Record a non-fatal validation concern."""
        self.warnings.append(message)

    def as_dict(self) -> dict:
        """Serializable representation used inside calibration profiles."""
        return {
            "is_valid": self.is_valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ValidationResult":
        """Rebuild a ValidationResult from its serialized form."""
        return cls(
            errors=list(data.get("errors", [])),
            warnings=list(data.get("warnings", [])),
            metrics=dict(data.get("metrics", {})),
        )


# ---------------------------------------------------------------------------
# Low-level checks
# ---------------------------------------------------------------------------

def as_point_array(
    points: object, name: str = "points"
) -> np.ndarray:
    """
    Coerce an input into a validated ``(N, 2)`` float64 point array.

    Accepts ``(N, 2)`` arrays, lists of ``(x, y)`` pairs, or single
    ``(x, y)`` pairs (which become a 1-point array).

    Raises
    ------
    CalibrationValidationError
        When the input cannot be interpreted as finite 2-D points.
    """
    if points is None:
        raise CalibrationValidationError(f"{name} must not be None.")
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1 and arr.size == 2:
        arr = arr.reshape(1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CalibrationValidationError(
            f"{name} must have shape (N, 2) with (x, y) columns, got "
            f"shape {arr.shape}."
        )
    if arr.shape[0] == 0:
        raise CalibrationValidationError(f"{name} is empty.")
    if not np.all(np.isfinite(arr)):
        raise CalibrationValidationError(
            f"{name} contains non-finite coordinates."
        )
    return arr


def find_duplicates(
    points: np.ndarray, tolerance: float
) -> List[Tuple[int, int]]:
    """
    Return index pairs of points closer than *tolerance* (Euclidean)."""
    duplicates: List[Tuple[int, int]] = []
    n = points.shape[0]
    for i, j in combinations(range(n), 2):
        if np.linalg.norm(points[i] - points[j]) < tolerance:
            duplicates.append((i, j))
    return duplicates


def is_collinear(points: np.ndarray, min_area: float) -> bool:
    """
    Return True when all *points* lie on (or within a degenerate
    neighbourhood of) a single straight line.

    A point set is collinear when the centred coordinate matrix has
    rank < 2, i.e. its second singular value is below the threshold
    implied by *min_area*.
    """
    if points.shape[0] < 3:
        return False
    centred = points - points.mean(axis=0)
    # Singular values of the centred 2-D coordinates.  For N points on
    # a line the second singular value is ~0.
    singular_values = np.linalg.svd(centred, compute_uv=False)
    if singular_values.size < 2:
        return True
    # Relate the area threshold to the second singular value: the
    # triangle area of any three spread points scales with s1 * s2.
    return bool(singular_values[1] < np.sqrt(max(min_area, 1e-12)))


# ---------------------------------------------------------------------------
# Point-set validation
# ---------------------------------------------------------------------------

def validate_point_set(
    points: object,
    name: str = "points",
    min_count: int = 1,
    config: Optional[CalibrationConfig] = None,
) -> ValidationResult:
    """
    Validate a single point set for shape, finiteness, duplicates, and
    collinearity.

    Parameters
    ----------
    points : array-like
        Candidate point set, ``(x, y)`` pairs.
    name : str
        Label used in error messages.
    min_count : int
        Minimum required number of points.
    config : CalibrationConfig, optional
        Supplies duplicate tolerance and collinearity thresholds.

    Returns
    -------
    ValidationResult
        With messages for every detected problem.
    """
    cfg = config if config is not None else CalibrationConfig()
    result = ValidationResult()

    try:
        arr = as_point_array(points, name)
    except CalibrationValidationError as exc:
        result.add_error(str(exc))
        return result

    if arr.shape[0] < min_count:
        result.add_error(
            f"{name} has {arr.shape[0]} points but at least {min_count} "
            f"are required."
        )

    duplicates = find_duplicates(arr, cfg.duplicate_point_tolerance)
    if duplicates:
        pairs = ", ".join(f"({i}, {j})" for i, j in duplicates)
        result.add_error(
            f"{name} contains duplicate or nearly-identical points at "
            f"indices: {pairs}. Duplicate points cannot constrain a "
            f"geometric transformation."
        )

    if is_collinear(arr, cfg.min_triangle_area):
        result.add_error(
            f"{name} is collinear or geometrically degenerate: all points "
            f"lie on a single line. A homography requires points spread "
            f"over a 2-D region."
        )

    result.metrics["point_count"] = int(arr.shape[0])
    return result


def validate_point_correspondences(
    image_points: object,
    real_world_points: object,
    config: Optional[CalibrationConfig] = None,
) -> ValidationResult:
    """
    Validate a pair of corresponding point sets for homography
    estimation.

    Checks both sets individually, verifies equal cardinality, and
    confirms the required minimum number of correspondences.
    """
    cfg = config if config is not None else CalibrationConfig()
    result = ValidationResult()

    try:
        src = as_point_array(image_points, "image_points")
        dst = as_point_array(real_world_points, "real_world_points")
    except CalibrationValidationError as exc:
        result.add_error(str(exc))
        return result

    if src.shape[0] != dst.shape[0]:
        result.add_error(
            f"image_points ({src.shape[0]}) and real_world_points "
            f"({dst.shape[0]}) must contain the same number of points."
        )

    if src.shape[0] < cfg.min_correspondences:
        result.add_error(
            f"At least {cfg.min_correspondences} point correspondences are "
            f"required for a homography, got {src.shape[0]}."
        )

    for name, arr in (("image_points", src), ("real_world_points", dst)):
        sub = validate_point_set(arr, name, min_count=cfg.min_correspondences, config=cfg)
        for error in sub.errors:
            result.add_error(error)
        for warning in sub.warnings:
            result.add_warning(warning)

    result.metrics["correspondence_count"] = int(src.shape[0])
    return result


# ---------------------------------------------------------------------------
# Homography / matrix validation
# ---------------------------------------------------------------------------

def validate_homography_matrix(matrix: object) -> ValidationResult:
    """
    Validate that *matrix* is a usable 3x3 homography.

    A valid homography is 3x3, finite, and non-singular (its
    determinant is meaningfully different from zero).
    """
    result = ValidationResult()

    if matrix is None:
        result.add_error("Homography matrix must not be None.")
        return result

    arr = np.asarray(matrix, dtype=np.float64)
    if arr.shape != (3, 3):
        result.add_error(
            f"Homography matrix must have shape (3, 3), got {arr.shape}."
        )
        return result
    if not np.all(np.isfinite(arr)):
        result.add_error("Homography matrix contains non-finite values.")
        return result

    determinant = float(np.linalg.det(arr))
    result.metrics["determinant"] = determinant
    if abs(determinant) < 1e-12:
        result.add_error(
            f"Homography matrix is singular (determinant={determinant:.3e}) "
            f"and cannot be inverted."
        )
    return result


def compute_reprojection_error(
    homography: np.ndarray, src: np.ndarray, dst: np.ndarray
) -> float:
    """
    Mean Euclidean reprojection error of *src* under *homography*
    versus *dst*.

    All inputs must already be validated ``(N, 2)`` arrays; the
    source points are transformed and compared with the destinations.
    """
    src_h = np.asarray(src, dtype=np.float64).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(src_h, np.asarray(homography, dtype=np.float64))
    projected = projected.reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if projected.shape[0] != dst.shape[0]:
        raise CalibrationValidationError(
            "Source and destination point counts differ during "
            "reprojection-error computation."
        )
    distances = np.linalg.norm(projected - dst, axis=1)
    return float(np.mean(distances))


# ---------------------------------------------------------------------------
# Scalar / dimension validation
# ---------------------------------------------------------------------------

def validate_reference_dimensions(
    known_length: float, pixel_length: float
) -> ValidationResult:
    """Validate that reference dimensions are positive numbers."""
    result = ValidationResult()
    if not isinstance(known_length, (int, float)) or known_length <= 0:
        result.add_error(
            f"known_length must be a positive number, got {known_length!r}."
        )
    if not isinstance(pixel_length, (int, float)) or pixel_length <= 0:
        result.add_error(
            f"pixel_length must be a positive number, got {pixel_length!r}."
        )
    return result


def validate_scale_value(pixels_per_unit: float) -> ValidationResult:
    """Validate a computed pixels-per-unit scale."""
    result = ValidationResult()
    if not isinstance(pixels_per_unit, (int, float)) or pixels_per_unit <= 0:
        result.add_error(
            f"pixels_per_unit must be a positive number, got "
            f"{pixels_per_unit!r}."
        )
    return result


def validate_output_dimensions(width: object, height: object) -> ValidationResult:
    """Validate corrected-plane output dimensions."""
    result = ValidationResult()
    for name, value in (("width", width), ("height", height)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            result.add_error(f"Output {name} must be an int, got {value!r}.")
        elif value < 1:
            result.add_error(f"Output {name} must be >= 1, got {value}.")
    return result
