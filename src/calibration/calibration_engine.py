"""
calibration.calibration_engine
-------------------------------
Central calibration API for Phase 6.

CalibrationEngine is the entry point for all calibration work.
It coordinates:

1. Reference-object scale calibration
   (``calibrate_scale``)
2. Perspective (homography-based) calibration
   (``calibrate_perspective``)
3. Perspective correction of images
   (``correct_image``)
4. Coordinate transformation after calibration
   (``transform_to_plane`` / ``transform_to_image``)
5. Profile creation, validation, persistence, and activation
   (via the embedded CalibrationManager)

The engine separates *computation* from *storage*: every calibrate
method returns a CalibrationProfile without side-effects; calling
``save_and_activate`` explicitly persists and activates it.

Usage
-----
    from src.calibration.calibration_engine import CalibrationEngine

    engine = CalibrationEngine()

    # Approach A — Scale calibration
    profile = engine.calibrate_scale(
        known_length=10.0, pixel_length=500.0, unit="cm"
    )
    engine.save_and_activate(profile)

    # Approach B — Perspective calibration
    profile = engine.calibrate_perspective(
        image_points=img_pts, real_world_points=rw_pts
    )
    engine.save_and_activate(profile)

    # Coordinate transform (requires an active perspective profile)
    plane_coords = engine.transform_to_plane(pixel_points)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from src.calibration.calibration_config import CalibrationConfig
from src.calibration.calibration_manager import CalibrationManager
from src.calibration.calibration_profile import (
    CalibrationMethod,
    CalibrationProfile,
    CalibrationStatus,
)
from src.calibration.calibration_validator import (
    compute_reprojection_error,
    validate_homography_matrix,
    validate_point_correspondences,
    validate_reference_dimensions,
    ValidationResult,
)
from src.calibration.coordinate_transformer import CoordinateTransformer
from src.calibration.exceptions import (
    CalibrationError,
    CoordinateTransformError,
    HomographyError,
    InvalidScaleError,
    PerspectiveCorrectionError,
    ProfileValidationError,
)
from src.calibration.homography_calculator import HomographyCalculator
from src.calibration.perspective_corrector import PerspectiveCorrector
from src.calibration.scale_calibrator import ScaleCalibrator
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class CalibrationEngine:
    """
    Unified calibration interface that coordinates all Phase 6
    sub-modules.
    """

    def __init__(
        self,
        config: Optional[CalibrationConfig] = None,
        profiles_dir: Optional[Path] = None,
    ) -> None:
        """
        Parameters
        ----------
        config : CalibrationConfig, optional
            Shared calibration configuration.  When omitted a default
            configuration is used.
        profiles_dir : Path, optional
            Override the default JSON profile storage directory.
        """
        self._config = config if config is not None else CalibrationConfig()
        self._scale_calibrator = ScaleCalibrator(self._config)
        self._homography_calc = HomographyCalculator(self._config)
        self._perspective_corrector = PerspectiveCorrector(self._config)
        self._manager = CalibrationManager(profiles_dir)
        self._transformer: Optional[CoordinateTransformer] = None
        logger.debug("CalibrationEngine initialised.")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_calibrated(self) -> bool:
        """True when an active, usable calibration profile exists."""
        return self._manager.is_calibrated

    @property
    def active_profile(self) -> Optional[CalibrationProfile]:
        """The currently active CalibrationProfile, or None."""
        return self._manager.active_profile

    @property
    def manager(self) -> CalibrationManager:
        """Expose the underlying manager for direct queries."""
        return self._manager

    # ------------------------------------------------------------------
    # Approach A — Scale calibration
    # ------------------------------------------------------------------

    def calibrate_scale(
        self,
        known_length: float,
        pixel_length: float,
        unit: Optional[str] = None,
        name: Optional[str] = None,
        source_image_size: Optional[Tuple[int, int]] = None,
    ) -> CalibrationProfile:
        """
        Compute a pixels-per-unit scale from a known reference object
        and return a CalibrationProfile.

        Parameters
        ----------
        known_length : float
            Physical length of the reference object (in *unit*).
        pixel_length : float
            Measured image extent of the same object in pixels.
        unit : str, optional
            Physical unit override (``mm``, ``cm``, ``m``, ``in``).
            Defaults to the configured unit.
        name : str, optional
            Human-readable profile name.
        source_image_size : (int, int), optional
            ``(width, height)`` of the source image, for record-keeping.

        Returns
        -------
        CalibrationProfile
            Status is ``VALID`` when calibration succeeded.

        Raises
        ------
        InvalidScaleError
            On invalid inputs.
        """
        selected_unit = unit if unit is not None else self._config.unit
        scale_result = self._scale_calibrator.calibrate(
            known_length=known_length,
            pixel_length=pixel_length,
            unit=selected_unit,
        )

        # Build a ValidationResult for the profile
        validation = validate_reference_dimensions(known_length, pixel_length)
        status = (
            CalibrationStatus.VALID if validation.is_valid
            else CalibrationStatus.INVALID
        )

        profile = CalibrationProfile(
            name=name or f"scale_{selected_unit}_{known_length}{selected_unit}",
            method=CalibrationMethod.SCALE,
            unit=selected_unit,
            reference_length=float(known_length),
            reference_pixel_length=float(pixel_length),
            pixels_per_unit=scale_result.pixels_per_unit,
            source_image_size=source_image_size,
            validation=validation,
            status=status,
        )
        logger.info(
            "Scale calibration complete: %.4f px/%s. Profile id=%s.",
            scale_result.pixels_per_unit, selected_unit, profile.profile_id,
        )
        return profile

    # ------------------------------------------------------------------
    # Approach B — Perspective calibration
    # ------------------------------------------------------------------

    def calibrate_perspective(
        self,
        image_points: object,
        real_world_points: object,
        unit: Optional[str] = None,
        output_size: Optional[Tuple[int, int]] = None,
        name: Optional[str] = None,
        source_image_size: Optional[Tuple[int, int]] = None,
        use_ransac: Optional[bool] = None,
        ransac_reproj_threshold: Optional[float] = None,
    ) -> CalibrationProfile:
        """
        Compute a homography from planar point correspondences and
        return a CalibrationProfile.

        All *image_points* and *real_world_points* must correspond to
        the same physical plane.  A homography corrects only on-plane
        geometry.

        Parameters
        ----------
        image_points : array-like (N, 2)
            Pixel coordinates ``(x, y)`` of reference points in the
            image.
        real_world_points : array-like (N, 2)
            Physical coordinates ``(x, y)`` of the same reference
            points on the reference plane (in *unit*).
        unit : str, optional
            Physical unit override.
        output_size : (int, int), optional
            ``(width, height)`` of the corrected plane in pixels.
        name : str, optional
            Human-readable profile name.
        source_image_size : (int, int), optional
            ``(width, height)`` of the source image.
        use_ransac : bool, optional
            Override the RANSAC flag in config.
        ransac_reproj_threshold : float, optional
            Override the RANSAC threshold.

        Returns
        -------
        CalibrationProfile
            Status is ``VALID`` when the homography is usable.

        Raises
        ------
        HomographyError
            When the point correspondences are invalid.
        """
        selected_unit = unit if unit is not None else self._config.unit
        plane_w = output_size[0] if output_size else self._config.plane_width
        plane_h = output_size[1] if output_size else self._config.plane_height

        hom_result = self._homography_calc.compute(
            image_points=image_points,
            real_world_points=real_world_points,
            use_ransac=use_ransac,
            ransac_reproj_threshold=ransac_reproj_threshold,
        )

        # Build a ValidationResult that includes reprojection info
        validation = validate_point_correspondences(
            image_points, real_world_points, self._config
        )
        validation.metrics["reprojection_error"] = hom_result.reprojection_error
        validation.metrics["inlier_count"] = hom_result.inlier_count
        validation.metrics["point_count"] = hom_result.point_count

        if hom_result.reprojection_error > self._config.max_reprojection_error:
            validation.add_warning(
                f"Mean reprojection error "
                f"({hom_result.reprojection_error:.4f}) exceeds the "
                f"configured maximum ({self._config.max_reprojection_error}). "
                f"The calibration may be inaccurate."
            )

        status = (
            CalibrationStatus.VALID if validation.is_valid
            else CalibrationStatus.INVALID
        )

        profile = CalibrationProfile(
            name=name or f"perspective_{selected_unit}",
            method=CalibrationMethod.PERSPECTIVE,
            unit=selected_unit,
            homography=hom_result.matrix,
            source_image_size=source_image_size,
            plane_size=(plane_w, plane_h),
            validation=validation,
            status=status,
        )

        logger.info(
            "Perspective calibration complete: %d/%d inliers, "
            "reproj err=%.4f. Profile id=%s.",
            hom_result.inlier_count, hom_result.point_count,
            hom_result.reprojection_error, profile.profile_id,
        )
        return profile

    # ------------------------------------------------------------------
    # Image correction
    # ------------------------------------------------------------------

    def correct_image(
        self,
        image: np.ndarray,
        output_size: Optional[Tuple[int, int]] = None,
        profile: Optional[CalibrationProfile] = None,
    ) -> np.ndarray:
        """
        Apply perspective correction to *image* using the active (or
        supplied) perspective profile.

        Returns a **new** corrected image; the input is never modified.

        Raises
        ------
        CalibrationError
            When no usable perspective profile is available.
        PerspectiveCorrectionError
            When correction fails.
        """
        cal_profile = profile or self._manager.active_profile
        if cal_profile is None or not cal_profile.is_perspective:
            raise CalibrationError(
                "No active perspective calibration profile. Run "
                "calibrate_perspective() and activate the profile first."
            )
        if cal_profile.homography is None:
            raise CalibrationError(
                f"Profile {cal_profile.profile_id} has no homography."
            )
        H = cal_profile.homography
        # For warpPerspective we need the inverse (plane → image) if the
        # homography maps image → plane; cv2.warpPerspective maps the
        # destination to source automatically, so we pass H directly.
        return self._perspective_corrector.correct(image, H, output_size)

    # ------------------------------------------------------------------
    # Coordinate transformation
    # ------------------------------------------------------------------

    def _ensure_transformer(
        self, profile: Optional[CalibrationProfile] = None
    ) -> CoordinateTransformer:
        """Return a CoordinateTransformer for the active/supplied profile."""
        cal_profile = profile or self._manager.active_profile
        if cal_profile is None or not cal_profile.is_perspective:
            raise CoordinateTransformError(
                "Coordinate transformation requires an active perspective "
                "calibration profile."
            )
        if cal_profile.homography is None:
            raise CoordinateTransformError(
                f"Profile {cal_profile.profile_id} has no homography."
            )
        return CoordinateTransformer(cal_profile.homography)

    def transform_to_plane(
        self,
        points: object,
        profile: Optional[CalibrationProfile] = None,
    ) -> np.ndarray:
        """
        Map image (pixel) *points* to calibration-plane coordinates.

        Returns np.ndarray of shape (N, 2).
        """
        transformer = self._ensure_transformer(profile)
        return transformer.to_plane(points)

    def transform_to_image(
        self,
        points: object,
        profile: Optional[CalibrationProfile] = None,
    ) -> np.ndarray:
        """
        Map calibration-plane *points* back to image (pixel)
        coordinates.

        Returns np.ndarray of shape (N, 2).
        """
        transformer = self._ensure_transformer(profile)
        return transformer.to_image(points)

    # ------------------------------------------------------------------
    # Profile lifecycle
    # ------------------------------------------------------------------

    def save_and_activate(self, profile: CalibrationProfile) -> Path:
        """
        Save *profile* to disk and set it as the active calibration.

        Returns
        -------
        Path
            Path to the saved JSON file.

        Raises
        ------
        ProfileValidationError
            When the profile fails pre-activation validation.
        ProfileStorageError
            When the JSON cannot be written.
        """
        path = self._manager.save(profile)
        self._manager.activate(profile)
        return path

    def load_and_activate(self, profile_id: str) -> CalibrationProfile:
        """
        Load a profile by id from disk and activate it.

        Raises
        ------
        ProfileNotFoundError, ProfileStorageError, ProfileValidationError
        """
        profile = self._manager.load(profile_id)
        self._manager.activate(profile)
        return profile
