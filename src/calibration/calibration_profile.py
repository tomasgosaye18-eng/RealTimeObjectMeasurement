"""
calibration.calibration_profile
-------------------------------
Structured, JSON-serializable calibration data model (Phase 6).

A CalibrationProfile is the single artifact handed from the
calibration subsystem to Phase 7 (measurement).  It captures
everything Phase 7 needs to convert pixel geometry into physical
units, for either calibration approach:

- ``SCALE``      : a pixels-per-unit factor plus its reference inputs.
- ``PERSPECTIVE``: a homography (image -> plane), its inverse, and
                   the corrected-plane dimensions.

Optional fields are ``None`` when they do not apply to the
calibration method; ``to_json`` / ``from_json`` handle them
gracefully.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.calibration.calibration_validator import ValidationResult
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class CalibrationMethod(str, Enum):
    """Which calibration approach produced this profile."""

    SCALE = "scale"
    PERSPECTIVE = "perspective"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


class CalibrationStatus(str, Enum):
    """Lifecycle state of a profile."""

    PENDING = "pending"
    VALID = "valid"
    INVALID = "invalid"
    ACTIVE = "active"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


# ---------------------------------------------------------------------------
# Profile dataclass
# ---------------------------------------------------------------------------

def _new_id() -> str:
    """Generate a reasonably unique, filesystem-safe profile id."""
    return datetime.now().strftime("cal_%Y%m%d_%H%M%S_%f")


@dataclass
class CalibrationProfile:
    """
    Complete description of one calibration.

    Attributes
    ----------
    profile_id : str
        Unique identifier, also used as the JSON storage filename.
    name : str
        Human-readable profile name.
    method : CalibrationMethod
        ``SCALE`` or ``PERSPECTIVE``.
    created_at : str
        ISO-8601 creation timestamp.
    reference_length : float, optional
        Known physical length of the reference object (SCALE only).
    reference_pixel_length : float, optional
        Pixel extent of the reference object (SCALE only).
    unit : str
        Physical unit (``mm``, ``cm``, ``m``, ``in``).
    pixels_per_unit : float, optional
        Scale factor (SCALE only).
    homography : np.ndarray, optional
        3x3 image -> plane matrix (PERSPECTIVE only).
    inverse_homography : np.ndarray, optional
        3x3 plane -> image matrix (PERSPECTIVE only).
    source_image_size : tuple, optional
        ``(width, height)`` of the image the calibration was
        performed on.
    plane_size : tuple, optional
        ``(width, height)`` of the perspective-corrected plane
        (PERSPECTIVE only).
    validation : ValidationResult
        Validation outcome recorded at calibration time.
    status : CalibrationStatus
        Current lifecycle state.
    """

    profile_id: str = field(default_factory=_new_id)
    name: str = "unnamed calibration"
    method: CalibrationMethod = CalibrationMethod.SCALE
    created_at: str = field(
        default_factory=lambda: datetime.now().isoformat()
    )
    # Scale calibration inputs
    reference_length: Optional[float] = None
    reference_pixel_length: Optional[float] = None
    unit: str = "cm"
    pixels_per_unit: Optional[float] = None
    # Perspective calibration data
    homography: Optional[np.ndarray] = None
    inverse_homography: Optional[np.ndarray] = None
    source_image_size: Optional[Tuple[int, int]] = None
    plane_size: Optional[Tuple[int, int]] = None
    # Validation / status
    validation: ValidationResult = field(default_factory=ValidationResult)
    status: CalibrationStatus = CalibrationStatus.PENDING

    # ------------------------------------------------------------------
    # Type coercion on construction
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        if isinstance(self.method, str):
            self.method = CalibrationMethod(self.method)
        if isinstance(self.status, str):
            self.status = CalibrationStatus(self.status)
        if (
            self.method is CalibrationMethod.PERSPECTIVE
            and self.homography is not None
            and self.inverse_homography is None
        ):
            self.inverse_homography = np.linalg.inv(
                np.asarray(self.homography, dtype=np.float64)
            )

    # ------------------------------------------------------------------
    # Convenience queries
    # ------------------------------------------------------------------

    @property
    def is_perspective(self) -> bool:
        """True when this profile carries a homography."""
        return self.method is CalibrationMethod.PERSPECTIVE

    @property
    def is_scale(self) -> bool:
        """True when this profile carries a pixels-per-unit factor."""
        return self.method is CalibrationMethod.SCALE

    @property
    def is_usable(self) -> bool:
        """True when the profile contains the data its method requires."""
        if self.status is CalibrationStatus.INVALID:
            return False
        if not self.validation.is_valid:
            return False
        if self.method is CalibrationMethod.SCALE:
            return self.pixels_per_unit is not None and self.pixels_per_unit > 0
        return (
            self.homography is not None
            and self.inverse_homography is not None
        )

    def summary(self) -> str:
        """One-line human-readable summary of the profile."""
        if self.is_scale:
            scale = (
                f"{self.pixels_per_unit:.4f} px/{self.unit}"
                if self.pixels_per_unit is not None
                else "no scale"
            )
            return (
                f"[{self.profile_id}] {self.name} (scale, {scale}, "
                f"status={self.status})"
            )
        return (
            f"[{self.profile_id}] {self.name} (perspective, "
            f"plane={self.plane_size}, unit={self.unit}, "
            f"status={self.status})"
        )

    # ------------------------------------------------------------------
    # JSON serialization
    # ------------------------------------------------------------------

    def to_json(self, indent: int = 2) -> str:
        """
        Serialize the profile to a JSON string.

        Homography matrices become nested lists; missing optionals
        become ``null``.
        """
        data: Dict[str, Any] = {
            "profile_id": self.profile_id,
            "name": self.name,
            "method": self.method.value,
            "created_at": self.created_at,
            "unit": self.unit,
            "reference_length": self.reference_length,
            "reference_pixel_length": self.reference_pixel_length,
            "pixels_per_unit": self.pixels_per_unit,
            "homography": (
                np.asarray(self.homography).tolist()
                if self.homography is not None else None
            ),
            "inverse_homography": (
                np.asarray(self.inverse_homography).tolist()
                if self.inverse_homography is not None else None
            ),
            "source_image_size": (
                list(self.source_image_size)
                if self.source_image_size is not None else None
            ),
            "plane_size": (
                list(self.plane_size)
                if self.plane_size is not None else None
            ),
            "validation": self.validation.as_dict(),
            "status": self.status.value,
        }
        return json.dumps(data, indent=indent)

    def save(self, path) -> None:
        """Write the serialized profile to *path* (a ``pathlib.Path``)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        logger.debug("Profile %s saved to %s.", self.profile_id, path)

    @classmethod
    def from_json(cls, text: str) -> "CalibrationProfile":
        """
        Rebuild a CalibrationProfile from its JSON serialization.

        Raises
        ------
        ValueError
            When the text is not valid JSON for a profile.
        """
        data = json.loads(text)
        required = {"profile_id", "name", "method", "created_at", "unit"}
        missing = required - data.keys()
        if missing:
            raise ValueError(
                f"Profile JSON is missing required keys: {sorted(missing)}."
            )
        homography = (
            np.asarray(data["homography"], dtype=np.float64)
            if data.get("homography") is not None else None
        )
        inverse = (
            np.asarray(data["inverse_homography"], dtype=np.float64)
            if data.get("inverse_homography") is not None else None
        )
        source_size = (
            tuple(int(v) for v in data["source_image_size"])
            if data.get("source_image_size") else None
        )
        plane_size = (
            tuple(int(v) for v in data["plane_size"])
            if data.get("plane_size") else None
        )
        return cls(
            profile_id=str(data["profile_id"]),
            name=str(data.get("name", "unnamed calibration")),
            method=CalibrationMethod(data["method"]),
            created_at=str(data["created_at"]),
            unit=str(data.get("unit", "cm")),
            reference_length=data.get("reference_length"),
            reference_pixel_length=data.get("reference_pixel_length"),
            pixels_per_unit=data.get("pixels_per_unit"),
            homography=homography,
            inverse_homography=inverse,
            source_image_size=source_size,
            plane_size=plane_size,
            validation=ValidationResult.from_dict(
                data.get("validation", {}) or {}
            ),
            status=CalibrationStatus(data.get("status", "pending")),
        )

    @classmethod
    def load(cls, path) -> "CalibrationProfile":
        """Load a profile from a JSON file at *path*."""
        text = path.read_text(encoding="utf-8")
        return cls.from_json(text)
