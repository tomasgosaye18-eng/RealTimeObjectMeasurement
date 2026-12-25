"""
tests.calibration.test_perspective_corrector
----------------------------------------------
Unit tests for src.calibration.perspective_corrector.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.calibration.perspective_corrector import PerspectiveCorrector
from src.calibration.exceptions import PerspectiveCorrectionError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def corrector() -> PerspectiveCorrector:
    return PerspectiveCorrector()


@pytest.fixture()
def test_image() -> np.ndarray:
    """A 200x200 BGR image with distinct quadrant colours."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[:100, :100] = (255, 0, 0)      # top-left: blue
    img[:100, 100:] = (0, 255, 0)      # top-right: green
    img[100:, :100] = (0, 0, 255)      # bottom-left: red
    img[100:, 100:] = (255, 255, 0)    # bottom-right: cyan
    return img


@pytest.fixture()
def identity_homography() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


@pytest.fixture()
def scale_homography() -> np.ndarray:
    """A simple 2x zoom."""
    return np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Valid corrections
# ---------------------------------------------------------------------------

class TestValidCorrection:
    def test_identity_preserves_size(self, corrector, test_image, identity_homography):
        corrected = corrector.correct(test_image, identity_homography, (200, 200))
        assert corrected.shape == (200, 200, 3)
        # Identity transform reproduces the original content.
        np.testing.assert_array_equal(corrected, test_image)

    def test_output_dimensions_configurable(
        self, corrector, test_image, identity_homography
    ):
        corrected = corrector.correct(test_image, identity_homography, (100, 50))
        assert corrected.shape == (50, 100, 3)

    def test_default_output_size(self, corrector, test_image, identity_homography):
        corrected = corrector.correct(test_image, identity_homography)
        # Defaults from CalibrationConfig: 800x600.
        assert corrected.shape == (600, 800, 3)

    def test_scale_homography_zooms(self, corrector, test_image, scale_homography):
        corrected = corrector.correct(test_image, scale_homography, (200, 200))
        # Under a 2x zoom the top-left quadrant should fill the output.
        top_left = corrected[50, 50]
        np.testing.assert_allclose(top_left, (255, 0, 0), atol=10)

    def test_translation_homography(self, corrector, test_image):
        # H translates source points *forward* by (100, 100).
        # cv2.warpPerspective maps dst → src via H^-1, so the destination
        # pixel (0,0) maps to source pixel (-100, -100) which is outside
        # the image — it fills with black.  Destination pixel (100, 100)
        # maps to source (0, 0): the top-left blue quadrant.
        H = np.array(
            [
                [1.0, 0.0, 100.0],
                [0.0, 1.0, 100.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        corrected = corrector.correct(test_image, H, (200, 200))
        # (100, 100) in the output receives source pixel (0, 0) → blue.
        np.testing.assert_allclose(corrected[100, 100], (255, 0, 0), atol=10)


# ---------------------------------------------------------------------------
# Original image preservation
# ---------------------------------------------------------------------------

class TestOriginalImagePreservation:
    def test_original_not_modified(
        self, corrector, test_image, identity_homography
    ):
        original_copy = test_image.copy()
        corrector.correct(test_image, identity_homography, (200, 200))
        np.testing.assert_array_equal(test_image, original_copy)

    def test_scale_original_not_modified(self, corrector, test_image, scale_homography):
        original_copy = test_image.copy()
        corrector.correct(test_image, scale_homography)
        np.testing.assert_array_equal(test_image, original_copy)


# ---------------------------------------------------------------------------
# Invalid inputs
# ---------------------------------------------------------------------------

class TestInvalidInputs:
    def test_invalid_homography_shape(
        self, corrector, test_image
    ):
        with pytest.raises(PerspectiveCorrectionError, match="3x3|shape"):
            corrector.correct(test_image, np.eye(4))

    def test_singular_homography(self, corrector, test_image):
        with pytest.raises(PerspectiveCorrectionError, match="singular|Invalid homography"):
            corrector.correct(test_image, np.zeros((3, 3)))

    def test_none_homography(self, corrector, test_image):
        with pytest.raises(PerspectiveCorrectionError):
            corrector.correct(test_image, None)

    def test_none_image(self, corrector, identity_homography):
        with pytest.raises(PerspectiveCorrectionError):
            corrector.correct(None, identity_homography)

    def test_empty_image(self, corrector, identity_homography):
        with pytest.raises(PerspectiveCorrectionError):
            corrector.correct(np.empty((0, 0, 3), dtype=np.uint8), identity_homography)

    def test_invalid_output_size(self, corrector, test_image, identity_homography):
        with pytest.raises(PerspectiveCorrectionError, match="width|height"):
            corrector.correct(test_image, identity_homography, (0, 100))

    def test_non_tuple_output_size(self, corrector, test_image, identity_homography):
        with pytest.raises(PerspectiveCorrectionError, match="output_size"):
            corrector.correct(test_image, identity_homography, [300])

    def test_grayscale_image_accepted(
        self, corrector, identity_homography
    ):
        gray = np.full((50, 50), 128, dtype=np.uint8)
        corrected = corrector.correct(gray, identity_homography, (50, 50))
        assert corrected.shape == (50, 50)
