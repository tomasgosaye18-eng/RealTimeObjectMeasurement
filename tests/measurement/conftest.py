"""
Shared pytest fixtures for Phase 7 measurement tests.

Provides synthetic detected objects, calibration profiles, and
contours so each test file can focus on its own assertions.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration.calibration_profile import (
    CalibrationMethod,
    CalibrationProfile,
    CalibrationStatus,
)
from src.calibration.calibration_validator import ValidationResult
from src.detection.detection_result import BoundingBox, DetectedObject


# ---------------------------------------------------------------------------
# Helpers — contour factories
# ---------------------------------------------------------------------------

def rectangle_contour(x: int, y: int, w: int, h: int) -> np.ndarray:
    """Return an (N,1,2) int32 contour tracing a rectangle."""
    pts = np.array([
        [[x,     y    ]],
        [[x + w, y    ]],
        [[x + w, y + h]],
        [[x,     y + h]],
    ], dtype=np.int32)
    return pts


def _make_validation() -> ValidationResult:
    return ValidationResult()


# ---------------------------------------------------------------------------
# Detection fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_bbox() -> BoundingBox:
    """500×250 bbox at (10, 10)."""
    return BoundingBox(x=10, y=10, width=500, height=250)


@pytest.fixture
def simple_contour(simple_bbox: BoundingBox) -> np.ndarray:
    """Rectangular contour matching simple_bbox."""
    return rectangle_contour(
        simple_bbox.x, simple_bbox.y,
        simple_bbox.width, simple_bbox.height,
    )


@pytest.fixture
def simple_object(simple_bbox: BoundingBox, simple_contour: np.ndarray) -> DetectedObject:
    """
    Synthetic DetectedObject.

    Rectangle: 500 px wide × 250 px tall at (10,10).
    contour_area = 500×250 = 125 000 px²
    perimeter   = 2*(500+250) = 1500 px
    """
    import cv2
    contour_f32 = simple_contour.astype(np.float32)
    contour_area = float(cv2.contourArea(contour_f32))
    perimeter = float(cv2.arcLength(contour_f32, True))
    return DetectedObject(
        object_id=0,
        bbox=simple_bbox,
        contour=simple_contour,
        contour_area=contour_area,
        perimeter=perimeter,
        aspect_ratio=simple_bbox.width / simple_bbox.height,
        solidity=1.0,
    )


@pytest.fixture
def scale_profile() -> CalibrationProfile:
    """
    Scale profile: 50 px/cm → used for the canonical 500×250 test.
    Expected: width=10 cm, height=5 cm, area=50 cm², perimeter=30 cm.
    """
    validation = _make_validation()
    return CalibrationProfile(
        profile_id="test_scale",
        name="Test Scale 50 px/cm",
        method=CalibrationMethod.SCALE,
        unit="cm",
        pixels_per_unit=50.0,
        validation=validation,
        status=CalibrationStatus.ACTIVE,
    )


@pytest.fixture
def perspective_profile() -> CalibrationProfile:
    """
    Perspective profile backed by a known homography.

    The homography maps a 100×100 pixel square to a 10×10 cm plane,
    giving a nominal scale of 10 px/cm for points inside the square.
    """
    # Source (image pixels):  four corners of a 100×100 pixel square.
    src = np.array([
        [0.0,   0.0 ],
        [100.0, 0.0 ],
        [100.0, 100.0],
        [0.0,   100.0],
    ], dtype=np.float64)
    # Destination (plane cm): 10 cm × 10 cm square.
    dst = np.array([
        [0.0,  0.0 ],
        [10.0, 0.0 ],
        [10.0, 10.0],
        [0.0,  10.0],
    ], dtype=np.float64)

    import cv2
    homography, _ = cv2.findHomography(src, dst)

    validation = _make_validation()
    return CalibrationProfile(
        profile_id="test_perspective",
        name="Test Perspective",
        method=CalibrationMethod.PERSPECTIVE,
        unit="cm",
        homography=homography,
        plane_size=(100, 100),
        validation=validation,
        status=CalibrationStatus.ACTIVE,
    )


@pytest.fixture
def invalid_profile() -> CalibrationProfile:
    """Profile whose validation has errors — must not be used."""
    validation = _make_validation()
    validation.add_error("Synthetic validation failure.")
    return CalibrationProfile(
        profile_id="bad_profile",
        name="Invalid",
        method=CalibrationMethod.SCALE,
        unit="cm",
        pixels_per_unit=50.0,
        validation=validation,
        status=CalibrationStatus.INVALID,
    )


@pytest.fixture
def zero_ppu_profile() -> CalibrationProfile:
    """Scale profile with zero pixels_per_unit — unusable."""
    validation = _make_validation()
    return CalibrationProfile(
        profile_id="zero_ppu",
        name="Zero PPU",
        method=CalibrationMethod.SCALE,
        unit="cm",
        pixels_per_unit=0.0,
        validation=validation,
        status=CalibrationStatus.ACTIVE,
    )
