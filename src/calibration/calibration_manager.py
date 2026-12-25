"""
calibration.calibration_manager
--------------------------------
Persistence and lifecycle management for CalibrationProfile objects
(Phase 6).

Profiles are stored as JSON files inside a configurable directory
(``CALIBRATION_PROFILES_DIR`` in the application settings, or a
path supplied at construction time).  The active profile is held in
memory and can be queried by any consumer that has access to the
manager instance.

Storage layout
--------------
    <profiles_dir>/
        <profile_id>.json
        <profile_id>.json
        …

Responsibilities
-----------------
- Save a profile to disk.
- Load a profile by id or path.
- List all available profile ids.
- Delete a profile safely.
- Validate a profile before activation.
- Set / clear the active calibration profile.
- Report whether the system is currently calibrated.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from src.calibration.calibration_profile import (
    CalibrationProfile,
    CalibrationStatus,
)
from src.calibration.calibration_validator import (
    validate_homography_matrix,
    validate_scale_value,
)
from src.calibration.exceptions import (
    ProfileNotFoundError,
    ProfileStorageError,
    ProfileValidationError,
)
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Default relative path used when no directory is supplied.
_DEFAULT_PROFILES_DIR = Path("results") / "calibration_profiles"


class CalibrationManager:
    """
    Manages saving, loading, listing, deleting, and activation of
    CalibrationProfile objects.
    """

    def __init__(
        self,
        profiles_dir: Optional[Path] = None,
    ) -> None:
        """
        Parameters
        ----------
        profiles_dir : Path, optional
            Directory for JSON profile files.  When omitted, the path
            is resolved relative to the application's project root via
            ``config.settings``.  When supplied, it is used as-is;
            absolute and relative paths are both accepted.
        """
        if profiles_dir is not None:
            self._dir = profiles_dir
        else:
            try:
                from config.settings import settings
                self._dir = settings.PROJECT_ROOT / "results" / "calibration_profiles"
            except ImportError:  # pragma: no cover
                self._dir = Path(".") / _DEFAULT_PROFILES_DIR

        self._dir.mkdir(parents=True, exist_ok=True)
        self._active: Optional[CalibrationProfile] = None
        logger.debug("CalibrationManager initialised; profiles dir: %s.", self._dir)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def profiles_dir(self) -> Path:
        """Absolute path to the JSON profile storage directory."""
        return self._dir.resolve()

    @property
    def active_profile(self) -> Optional[CalibrationProfile]:
        """Currently active CalibrationProfile, or None."""
        return self._active

    @property
    def is_calibrated(self) -> bool:
        """True when an active, usable profile is loaded."""
        return self._active is not None and self._active.is_usable

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, profile: CalibrationProfile) -> Path:
        """
        Persist *profile* to disk as ``<profiles_dir>/<id>.json``.

        Parameters
        ----------
        profile : CalibrationProfile
            The profile to store.

        Returns
        -------
        Path
            The file path where the profile was written.

        Raises
        ------
        ProfileStorageError
            When the file cannot be written.
        """
        path = self._dir / f"{profile.profile_id}.json"
        try:
            profile.save(path)
        except Exception as exc:
            raise ProfileStorageError(
                f"Could not save profile {profile.profile_id!r} to "
                f"{path}: {exc}"
            ) from exc
        logger.info("Profile %s saved to %s.", profile.profile_id, path)
        return path

    def load(self, profile_id: str) -> CalibrationProfile:
        """
        Load a profile from disk by its id.

        Raises
        ------
        ProfileNotFoundError
            When no matching file exists.
        ProfileStorageError
            When the file is corrupt or unreadable.
        """
        path = self._dir / f"{profile_id}.json"
        if not path.exists():
            raise ProfileNotFoundError(
                f"Profile {profile_id!r} not found in {self._dir}."
            )
        try:
            return CalibrationProfile.load(path)
        except (ValueError, KeyError) as exc:
            raise ProfileStorageError(
                f"Profile file {path} is malformed: {exc}"
            ) from exc

    def load_from_path(self, path: Path) -> CalibrationProfile:
        """
        Load a profile from an explicit file path.

        Raises
        ------
        ProfileNotFoundError, ProfileStorageError
        """
        if not path.exists():
            raise ProfileNotFoundError(f"Profile file not found: {path}.")
        try:
            return CalibrationProfile.load(path)
        except (ValueError, KeyError) as exc:
            raise ProfileStorageError(
                f"Profile file {path} is malformed: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Listing and deletion
    # ------------------------------------------------------------------

    def list_profiles(self) -> List[str]:
        """Return profile ids (without extension) of all stored profiles."""
        return [p.stem for p in sorted(self._dir.glob("*.json"))]

    def list_profiles_with_summary(self) -> Dict[str, str]:
        """Return ``{profile_id: summary_string}`` for all stored profiles."""
        result: Dict[str, str] = {}
        for pid in self.list_profiles():
            try:
                profile = self.load(pid)
                result[pid] = profile.summary()
            except (ProfileStorageError, ProfileNotFoundError) as exc:  # pragma: no cover
                result[pid] = f"[unreadable: {exc}]"
        return result

    def delete(self, profile_id: str) -> None:
        """
        Delete a profile file by id.

        If the deleted profile is currently active, the active profile
        is cleared.

        Raises
        ------
        ProfileNotFoundError
            When no matching file exists.
        """
        path = self._dir / f"{profile_id}.json"
        if not path.exists():
            raise ProfileNotFoundError(
                f"Profile {profile_id!r} not found; nothing to delete."
            )
        path.unlink()
        if self._active is not None and self._active.profile_id == profile_id:
            self._active = None
            logger.info(
                "Active profile %s was deleted; system is now uncalibrated.",
                profile_id,
            )
        logger.info("Profile %s deleted.", profile_id)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate_profile(self, profile: CalibrationProfile) -> bool:
        """
        Run structural validation on *profile* before activation.

        Returns True when the profile is usable; also updates
        ``profile.status`` and ``profile.validation``.

        This method does **not** raise — it modifies the profile in
        place and returns a bool, so callers can decide how to react.
        """
        from src.calibration.calibration_validator import ValidationResult

        result = ValidationResult()

        if profile.method.value == "scale":
            # Scale-specific checks
            scale_vr = validate_scale_value(profile.pixels_per_unit or 0)
            for e in scale_vr.errors:
                result.add_error(e)
        else:
            # Perspective-specific checks
            if profile.homography is None:
                result.add_error("Perspective profile is missing a homography.")
            else:
                matrix_vr = validate_homography_matrix(profile.homography)
                for e in matrix_vr.errors:
                    result.add_error(e)

        # Update profile state
        if result.is_valid:
            profile.status = CalibrationStatus.VALID
        else:
            profile.status = CalibrationStatus.INVALID

        # Merge new findings into the stored validation
        for e in result.errors:
            profile.validation.add_error(e)

        return result.is_valid

    # ------------------------------------------------------------------
    # Activation
    # ------------------------------------------------------------------

    def activate(self, profile: CalibrationProfile) -> None:
        """
        Set *profile* as the active calibration.

        Validates the profile first; raises ``ProfileValidationError``
        when it is not usable.

        Raises
        ------
        ProfileValidationError
            When the profile fails validation.
        """
        if not self.validate_profile(profile):
            raise ProfileValidationError(
                f"Profile {profile.profile_id!r} failed validation and "
                f"cannot be activated. Errors: "
                + "; ".join(profile.validation.errors)
            )
        profile.status = CalibrationStatus.ACTIVE
        self._active = profile
        logger.info("Profile %s activated.", profile.profile_id)

    def deactivate(self) -> None:
        """Clear the active calibration profile."""
        if self._active is not None:
            logger.info("Profile %s deactivated.", self._active.profile_id)
        self._active = None
