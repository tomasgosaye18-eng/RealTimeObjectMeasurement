"""
tests.test_contrast_enhancement
---------------------------------
Comprehensive tests for ContrastEnhancer (histogram equalisation + CLAHE).

All tests use in-memory NumPy arrays.  No physical camera is required.
"""

import numpy as np
import pytest

from src.preprocessing.contrast_enhancement import ContrastEnhancer
from src.preprocessing.exceptions import InvalidImageError, InvalidParameterError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def enhancer() -> ContrastEnhancer:
    return ContrastEnhancer()


@pytest.fixture
def gray_image() -> np.ndarray:
    """60×80 grayscale image with low contrast (narrow histogram)."""
    return np.full((60, 80), 100, dtype=np.uint8)


@pytest.fixture
def bgr_image() -> np.ndarray:
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    img[:, :, 0] = 60
    img[:, :, 1] = 100
    img[:, :, 2] = 160
    return img


@pytest.fixture
def gradient_gray() -> np.ndarray:
    """60×80 grayscale gradient — spread across a narrow range (100-155)."""
    img = np.tile(np.linspace(100, 155, 80, dtype=np.uint8), (60, 1))
    return img


# ---------------------------------------------------------------------------
# TestHistogramEqualization
# ---------------------------------------------------------------------------

class TestHistogramEqualization:

    def test_returns_ndarray(self, enhancer, gray_image):
        result = enhancer.histogram_equalization(gray_image)
        assert isinstance(result, np.ndarray)

    def test_output_is_2d(self, enhancer, gray_image):
        result = enhancer.histogram_equalization(gray_image)
        assert result.ndim == 2

    def test_dtype_uint8(self, enhancer, gray_image):
        result = enhancer.histogram_equalization(gray_image)
        assert result.dtype == np.uint8

    def test_shape_preserved_gray(self, enhancer, gray_image):
        result = enhancer.histogram_equalization(gray_image)
        assert result.shape == gray_image.shape

    def test_accepts_bgr_converts_to_gray(self, enhancer, bgr_image):
        result = enhancer.histogram_equalization(bgr_image)
        assert result.ndim == 2
        assert result.shape == (60, 80)

    def test_original_unchanged(self, enhancer, gradient_gray):
        original = gradient_gray.copy()
        enhancer.histogram_equalization(gradient_gray)
        np.testing.assert_array_equal(gradient_gray, original)

    def test_contrast_improved_on_narrow_histogram(self, enhancer, gradient_gray):
        """Output range should be wider than the narrow 100-155 input range."""
        result = enhancer.histogram_equalization(gradient_gray)
        input_range = int(gradient_gray.max()) - int(gradient_gray.min())
        output_range = int(result.max()) - int(result.min())
        assert output_range > input_range

    def test_flat_image_produces_valid_output(self, enhancer):
        """A perfectly uniform image is a degenerate case — must not crash."""
        flat = np.full((60, 80), 128, dtype=np.uint8)
        result = enhancer.histogram_equalization(flat)
        assert result.shape == (60, 80)
        assert result.dtype == np.uint8

    # --- Invalid inputs -----------------------------------------------

    def test_none_raises(self, enhancer):
        with pytest.raises(InvalidImageError):
            enhancer.histogram_equalization(None)

    def test_non_array_raises(self, enhancer):
        with pytest.raises(InvalidImageError):
            enhancer.histogram_equalization("image")

    def test_empty_array_raises(self, enhancer):
        with pytest.raises(InvalidImageError):
            enhancer.histogram_equalization(np.array([], dtype=np.uint8))

    def test_wrong_dtype_raises(self, enhancer):
        img = np.zeros((60, 80), dtype=np.float32)
        with pytest.raises(InvalidImageError):
            enhancer.histogram_equalization(img)

    def test_1d_array_raises(self, enhancer):
        with pytest.raises(InvalidImageError):
            enhancer.histogram_equalization(np.zeros(80, dtype=np.uint8))


# ---------------------------------------------------------------------------
# TestApplyClahe
# ---------------------------------------------------------------------------

class TestApplyClahe:

    def test_returns_ndarray(self, enhancer, gray_image):
        result = enhancer.apply_clahe(gray_image)
        assert isinstance(result, np.ndarray)

    def test_output_shape_grayscale(self, enhancer, gray_image):
        result = enhancer.apply_clahe(gray_image)
        assert result.shape == gray_image.shape

    def test_output_dtype_grayscale(self, enhancer, gray_image):
        result = enhancer.apply_clahe(gray_image)
        assert result.dtype == np.uint8

    def test_output_shape_color(self, enhancer, bgr_image):
        result = enhancer.apply_clahe(bgr_image)
        assert result.shape == bgr_image.shape

    def test_output_dtype_color(self, enhancer, bgr_image):
        result = enhancer.apply_clahe(bgr_image)
        assert result.dtype == np.uint8

    def test_original_unchanged_gray(self, enhancer, gradient_gray):
        original = gradient_gray.copy()
        enhancer.apply_clahe(gradient_gray)
        np.testing.assert_array_equal(gradient_gray, original)

    def test_original_unchanged_color(self, enhancer, bgr_image):
        original = bgr_image.copy()
        enhancer.apply_clahe(bgr_image)
        np.testing.assert_array_equal(bgr_image, original)

    def test_contrast_improved_on_narrow_histogram(self, enhancer, gradient_gray):
        result = enhancer.apply_clahe(gradient_gray)
        input_range = int(gradient_gray.max()) - int(gradient_gray.min())
        output_range = int(result.max()) - int(result.min())
        assert output_range >= input_range

    def test_custom_clip_limit(self, enhancer, gradient_gray):
        result = enhancer.apply_clahe(gradient_gray, clip_limit=4.0)
        assert result.shape == gradient_gray.shape

    def test_custom_tile_grid(self, enhancer, gradient_gray):
        result = enhancer.apply_clahe(gradient_gray, tile_grid_size=(4, 4))
        assert result.shape == gradient_gray.shape

    def test_clahe_object_cached(self, enhancer, gray_image):
        """Same parameters on consecutive calls should reuse the cached object."""
        enhancer.apply_clahe(gray_image, clip_limit=2.0, tile_grid_size=(8, 8))
        cache_before = len(enhancer._clahe_cache)
        enhancer.apply_clahe(gray_image, clip_limit=2.0, tile_grid_size=(8, 8))
        assert len(enhancer._clahe_cache) == cache_before

    def test_different_params_create_new_cache_entry(self, enhancer, gray_image):
        enhancer.apply_clahe(gray_image, clip_limit=2.0, tile_grid_size=(8, 8))
        enhancer.apply_clahe(gray_image, clip_limit=4.0, tile_grid_size=(8, 8))
        assert len(enhancer._clahe_cache) == 2

    def test_clear_cache(self, enhancer, gray_image):
        enhancer.apply_clahe(gray_image)
        enhancer.clear_cache()
        assert len(enhancer._clahe_cache) == 0

    def test_clear_cache_then_reuse(self, enhancer, gray_image):
        enhancer.apply_clahe(gray_image)
        enhancer.clear_cache()
        result = enhancer.apply_clahe(gray_image)
        assert result.shape == gray_image.shape

    # --- Invalid inputs -----------------------------------------------

    def test_none_raises(self, enhancer):
        with pytest.raises(InvalidImageError):
            enhancer.apply_clahe(None)

    def test_non_array_raises(self, enhancer):
        with pytest.raises(InvalidImageError):
            enhancer.apply_clahe(123)

    def test_empty_array_raises(self, enhancer):
        with pytest.raises(InvalidImageError):
            enhancer.apply_clahe(np.array([], dtype=np.uint8))

    def test_wrong_dtype_raises(self, enhancer):
        img = np.zeros((60, 80), dtype=np.float64)
        with pytest.raises(InvalidImageError):
            enhancer.apply_clahe(img)

    def test_negative_clip_limit_raises(self, enhancer, gray_image):
        with pytest.raises(InvalidParameterError):
            enhancer.apply_clahe(gray_image, clip_limit=-1.0)

    def test_zero_clip_limit_raises(self, enhancer, gray_image):
        with pytest.raises(InvalidParameterError):
            enhancer.apply_clahe(gray_image, clip_limit=0.0)

    def test_zero_tile_dimension_raises(self, enhancer, gray_image):
        with pytest.raises(InvalidParameterError):
            enhancer.apply_clahe(gray_image, tile_grid_size=(0, 8))

    def test_invalid_tile_grid_type_raises(self, enhancer, gray_image):
        with pytest.raises(InvalidParameterError):
            enhancer.apply_clahe(gray_image, tile_grid_size=8)

    def test_1d_array_raises(self, enhancer):
        with pytest.raises(InvalidImageError):
            enhancer.apply_clahe(np.zeros(80, dtype=np.uint8))

    def test_color_output_is_3d(self, enhancer, bgr_image):
        """LAB reconstruction must produce a 3-D BGR output."""
        result = enhancer.apply_clahe(bgr_image)
        assert result.ndim == 3
        assert result.shape[2] == 3
