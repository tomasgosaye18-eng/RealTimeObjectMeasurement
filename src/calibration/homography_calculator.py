"""
calibration.homography_calculator
--------------------------------
Homography computation for perspective calibration (Phase 6,
Approach B).

A homography is a 3x3 projective transformation that maps points of
one **plane** onto another plane.  In this project the source plane
is the image (pixels) and the destination plane is the calibrated
physical surface (real-world units), or vice versa.

Why four points?
----------------
A homography has 8 degrees of freedom (the ninth element is a scale).
Each point correspondence supplies two equations, so at least
``4 x 2 = 8`` equations — four non-collinear point correspondences —
are required to determine it uniquely.

A homography corrects distortion only for geometry lying **on the
calibrated plane**.  It cannot remove depth-dependent distortion of
objects above or below that plane.

Coordinate convention
---------------------
Both point sets are ``(N, 2)`` arrays with ``(x, y)`` columns:
``image_points`` in pixels, ``real_world_points`` in the calibration
unit (e.g. mm or cm) on the reference plane.

Usage
-----
    from src.calibration.homography_calculator import HomographyCalculator

    calc = HomographyCalculator()
    result = calc.compute(image_points, real_world_points)
    print(result.reprojection_error)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from src.calibration.calibration_config import CalibrationConfig
from src.calibration.calibration_validator import (
    compute_reprojection_error,
    validate_point_correspondences,
    validate_homography_matrix,
)
from src.calibration.exceptions import HomographyError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------

@dataclass
class HomographyResult:
    """
    Outcome of a homography estimation.

    Attributes
    ----------
    matrix : np.ndarray
        3x3 float64 homography mapping ``image_points`` to
        ``real_world_points`` (in the convention documented by the
        caller).
    method : str
        Estimation method used (``"ransac"`` or ``"least_squares"``).
    inlier_mask : np.ndarray or None
        Boolean-style mask (1 = inlier) when RANSAC was used, else None.
    inlier_count : int
        Number of inliers (all points when RANSAC was not used).
    point_count : int
        Total number of correspondences supplied.
    reprojection_error : float
        Mean Euclidean reprojection error over inlier correspondences,
        expressed in destination-plane units.
    """

    matrix: np.ndarray
    method: str
    inlier_mask: Optional[np.ndarray]
    inlier_count: int
    point_count: int
    reprojection_error: float

    def as_dict(self) -> dict:
        """Serializable representation for profile storage."""
        return {
            "method": self.method,
            "inlier_count": self.inlier_count,
            "point_count": self.point_count,
            "reprojection_error": self.reprojection_error,
        }


# ---------------------------------------------------------------------------
# HomographyCalculator
# ---------------------------------------------------------------------------

class HomographyCalculator:
    """
    Computes and sanity-checks homographies from point
    correspondences using ``cv2.findHomography``.
    """

    def __init__(self, config: Optional[CalibrationConfig] = None) -> None:
        self._config = config if config is not None else CalibrationConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        image_points: object,
        real_world_points: object,
        use_ransac: Optional[bool] = None,
        ransac_reproj_threshold: Optional[float] = None,
    ) -> HomographyResult:
        """
        Estimate a homography from at least four point
        correspondences.

        Parameters
        ----------
        image_points : array-like, shape (N, 2)
            Source points ``(x, y)`` in pixels.
        real_world_points : array-like, shape (N, 2)
            Destination points ``(x, y)`` in real-world units on the
            reference plane.  All points must lie on the same physical
            plane.
        use_ransac : bool, optional
            Override the configured RANSAC choice.  RANSAC discards
            outlier correspondences; plain least-squares uses all of
            them.
        ransac_reproj_threshold : float, optional
            Override the configured RANSAC reprojection threshold
            (in destination-plane units).

        Returns
        -------
        HomographyResult
            The homography, estimation metadata, and the mean
            reprojection error.

        Raises
        ------
        HomographyError
            When the point sets are invalid, insufficient, duplicated,
            collinear, or when OpenCV fails to produce a usable matrix.
        """
        # --- Validate point sets ---------------------------------------
        validation = validate_point_correspondences(
            image_points, real_world_points, self._config
        )
        if not validation.is_valid:
            message = "Homography cannot be computed: " + " ".join(
                f"[{e}]" for e in validation.errors
            )
            logger.error(message)
            raise HomographyError(message)

        src = np.asarray(image_points, dtype=np.float64).reshape(-1, 1, 2)
        dst = np.asarray(real_world_points, dtype=np.float64).reshape(-1, 1, 2)
        point_count = int(src.shape[0])

        # --- Choose estimation method ------------------------------------
        use_ransac = (
            self._config.use_ransac if use_ransac is None else use_ransac
        )
        threshold = (
            self._config.ransac_reproj_threshold
            if ransac_reproj_threshold is None
            else float(ransac_reproj_threshold)
        )
        if threshold <= 0:
            raise HomographyError(
                f"RANSAC reprojection threshold must be positive, got {threshold}."
            )

        method_flag = cv2.RANSAC if use_ransac else 0
        method_name = "ransac" if use_ransac else "least_squares"

        # --- OpenCV estimation --------------------------------------------
        try:
            matrix, mask = cv2.findHomography(
                src, dst, method_flag, threshold
            )
        except cv2.error as exc:  # pragma: no cover - defensive
            raise HomographyError(
                f"cv2.findHomography raised an internal error: {exc}"
            ) from exc

        if matrix is None:
            raise HomographyError(
                "cv2.findHomography failed: no matrix could be estimated "
                "from the supplied point correspondences."
            )

        matrix = np.asarray(matrix, dtype=np.float64)

        # --- Matrix sanity checks ----------------------------------------
        matrix_validation = validate_homography_matrix(matrix)
        if not matrix_validation.is_valid:
            raise HomographyError(
                "Estimated homography is invalid: "
                + " ".join(matrix_validation.errors)
            )

        # --- Inlier handling ----------------------------------------------
        if use_ransac and mask is not None:
            inlier_mask = np.asarray(mask).reshape(-1).astype(bool)
            inlier_count = int(inlier_mask.sum())
        else:
            inlier_mask = None
            inlier_count = point_count

        if inlier_count < self._config.min_inliers:
            raise HomographyError(
                f"Only {inlier_count} inlier correspondences survived "
                f"RANSAC (minimum required: {self._config.min_inliers}). "
                f"The point correspondences are inconsistent."
            )

        # --- Reprojection error (over inliers) ------------------------------
        if inlier_mask is not None:
            src_flat = src.reshape(-1, 2)[inlier_mask]
            dst_flat = dst.reshape(-1, 2)[inlier_mask]
        else:
            src_flat = src.reshape(-1, 2)
            dst_flat = dst.reshape(-1, 2)
        reprojection_error = compute_reprojection_error(
            matrix, src_flat, dst_flat
        )

        logger.info(
            "Homography computed via %s: %d/%d inliers, mean reprojection "
            "error %.4f.",
            method_name, inlier_count, point_count, reprojection_error,
        )

        return HomographyResult(
            matrix=matrix,
            method=method_name,
            inlier_mask=inlier_mask,
            inlier_count=inlier_count,
            point_count=point_count,
            reprojection_error=reprojection_error,
        )

    # ------------------------------------------------------------------

    def validate_reprojection(
        self, result: HomographyResult
    ) -> bool:
        """
        Return True when *result*'s reprojection error is within the
        configured maximum, False otherwise.
        """
        return (
            result.reprojection_error
            <= self._config.max_reprojection_error
        )

    @staticmethod
    def invert(homography: np.ndarray) -> np.ndarray:
        """
        Return the inverse of a validated homography.

        Raises
        ------
        HomographyError
            When the matrix is not a valid, invertible 3x3 array.
        """
        validation = validate_homography_matrix(homography)
        if not validation.is_valid:
            raise HomographyError(
                "Cannot invert homography: " + " ".join(validation.errors)
            )
        try:
            return np.linalg.inv(np.asarray(homography, dtype=np.float64))
        except np.linalg.LinAlgError as exc:
            raise HomographyError(f"Matrix inversion failed: {exc}") from exc
