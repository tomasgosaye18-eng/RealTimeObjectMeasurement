"""
tests.test_image_normalizer
-----------------------------
Comprehensive tests for src.preprocessing.image_normalizer.ImageNormalizer.

All tests use in-memory NumPy arrays.  No physical camera is required.
"""

import numpy as np
import pytest

from src.preprocessing.image_normalizer import ImageNormalizer
from src.preprocessing.exceptions import InvalidImageError, NormalizationError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def normalizer() -> ImageNormalizer:
    return ImageNormalizer()


@pytest.fixture
def gray_image() -> np.ndarray:
    """60×80 uint8 grayscale gradient from 50 to 200."""
    return np.tile(np.linspace(50, 200, 80, dtype=np.uint8), (60, 1))


@pytest.fixture
def bgr_image() -> np.ndarray:
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    img[:, :, 0] = 40
    img[:, :, 1] = 120
    img[:, :, 2] = 200
    return img


# ---------------------------------------------------------------------------
# TestNormalize
# ---------------------------------------------------------------------------

class TestNormalize:

    def test_returns_ndarray(self, normalizer, gray_image):
        result = normalizer.normalize(gray_image)
        assert isinstance(result, np.ndarray)

    def test_output_dtype_uint8(self, normalizer, gray_image):
        result = normalizer.normalize(gray_image)
        assert result.dtype == np.uint8

    def test_shape_preserved_gray(self, normalizer, gray_image):
        result = normalizer.normalize(gray_image)
        assert result.shape == gray_image.shape

    def test_shape_preserved_color(self, normalizer, bgr_image):
        result = normalizer.normalize(bgr_image)
        assert result.shape == bgr_image.shape

    def test_output_range_covers_full_scale(self, normalizer, gray_image):
        """Min-max normalisation should stretch the range to [0, 255]."""
        result = normalizer.normalize(gray_image, alpha=0.0, beta=255.0)
        assert int(result.min()) == 0
        assert int(result.max()) == 255

    def test_custom_alpha_beta(self, normalizer, gray_image):
        result = normalizer.normalize(gray_image, alpha=50.0, beta=200.0)
        assert result.min() >= 50
        assert result.max() <= 200

    def test_values_within_alpha_beta(self, normalizer, bgr_image):
        result = normalizer.normalize(bgr_image, alpha=0.0, beta=255.0)
        assert result.min() >= 0
        assert result.max() <= 255

    def test_original_unchanged_gray(self, normalizer, gray_image):
        original = gray_image.copy()
        normalizer.normalize(gray_image)
        np.testing.assert_array_equal(gray_image, original)

    def test_original_unchanged_color(self, normalizer, bgr_image):
        original = bgr_image.copy()
        normalizer.normalize(bgr_image)
        np.testing.assert_array_equal(bgr_image, original)

    def test_already_full_range_image(self, normalizer):
        """Image already spanning 0-255 — output should equal input."""
        img = np.tile(np.arange(0, 256, dtype=np.uint8), (1, 1))
        result = normalizer.normalize(img)
        assert result.min() == 0
        assert result.max() == 255

    def test_monotonic_order_preserved(self, normalizer):
        """Normalisation must not reverse the intensity ordering."""
        img = np.array([[10, 50, 100, 200]], dtype=np.uint8)
        result = normalizer.normalize(img)
        assert result[0, 0] < result[0, 1] < result[0, 2] < result[0, 3]

    def test_single_pixel_image(self, normalizer):
        """Single pixel — no range; min==max. Should not raise."""
        img = np.array([[128]], dtype=np.uint8)
        result = normalizer.normalize(img)
        assert result.shape == (1, 1)
        assert result.dtype == np.uint8

    def test_large_image(self, normalizer):
        img = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        result = normalizer.normalize(img)
        assert result.shape == img.shape
        assert result.dtype == np.uint8

    def test_accepts_float32_input(self, normalizer):
        """ImageNormalizer should handle float32 input (intermediate arrays)."""
        img = np.random.rand(60, 80).astype(np.float32) * 255
        result = normalizer.normalize(img)
        assert result.dtype == np.uint8
        assert result.shape == img.shape

    # --- Invalid inputs -----------------------------------------------

    def test_none_raises(self, normalizer):
        with pytest.raises(InvalidImageError):
            normalizer.normalize(None)

    def test_non_array_raises(self, normalizer):
        with pytest.raises(InvalidImageError):
            normalizer.normalize("not an image")

    def test_empty_array_raises(self, normalizer):
        with pytest.raises(InvalidImageError):
            normalizer.normalize(np.array([], dtype=np.uint8))

    def test_1d_array_raises(self, normalizer):
        with pytest.raises(InvalidImageError):
            normalizer.normalize(np.zeros(80, dtype=np.uint8))

    def test_4d_array_raises(self, normalizer):
        with pytest.raises(InvalidImageError):
            normalizer.normalize(np.zeros((2, 60, 80, 3), dtype=np.uint8))

    def test_equal_alpha_beta_raises(self, normalizer, gray_image):
        with pytest.raises(NormalizationError):
            normalizer.normalize(gray_image, alpha=100.0, beta=100.0)

    def test_alpha_greater_than_beta_raises(self, normalizer, gray_image):
        with pytest.raises(NormalizationError):
            normalizer.normalize(gray_image, alpha=200.0, beta=50.0)
