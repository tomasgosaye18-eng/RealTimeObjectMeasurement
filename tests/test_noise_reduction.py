"""
tests.test_noise_reduction
---------------------------
Comprehensive tests for src.preprocessing.noise_reduction.NoiseReducer.

All tests use in-memory NumPy arrays.  No physical camera is required.
"""

import numpy as np
import pytest

from src.preprocessing.noise_reduction import NoiseReducer
from src.preprocessing.exceptions import (
    InvalidImageError,
    InvalidKernelSizeError,
    InvalidParameterError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def reducer() -> NoiseReducer:
    return NoiseReducer()


@pytest.fixture
def bgr_image() -> np.ndarray:
    img = np.random.randint(0, 256, (60, 80, 3), dtype=np.uint8)
    return img


@pytest.fixture
def gray_image() -> np.ndarray:
    return np.random.randint(0, 256, (60, 80), dtype=np.uint8)


@pytest.fixture
def noisy_image() -> np.ndarray:
    """Uniform image with salt-and-pepper noise injected."""
    base = np.full((60, 80), 128, dtype=np.uint8)
    rng = np.random.default_rng(42)
    noise_mask = rng.choice([True, False], size=base.shape, p=[0.1, 0.9])
    base[noise_mask] = rng.choice([0, 255], size=noise_mask.sum())
    return base


# ---------------------------------------------------------------------------
# TestGaussianFilter
# ---------------------------------------------------------------------------

class TestGaussianFilter:

    def test_returns_ndarray(self, reducer, bgr_image):
        result = reducer.gaussian_filter(bgr_image)
        assert isinstance(result, np.ndarray)

    def test_shape_preserved_color(self, reducer, bgr_image):
        result = reducer.gaussian_filter(bgr_image)
        assert result.shape == bgr_image.shape

    def test_shape_preserved_gray(self, reducer, gray_image):
        result = reducer.gaussian_filter(gray_image)
        assert result.shape == gray_image.shape

    def test_dtype_uint8(self, reducer, bgr_image):
        result = reducer.gaussian_filter(bgr_image)
        assert result.dtype == np.uint8

    def test_original_unchanged(self, reducer, bgr_image):
        original = bgr_image.copy()
        reducer.gaussian_filter(bgr_image)
        np.testing.assert_array_equal(bgr_image, original)

    def test_custom_kernel_size(self, reducer, gray_image):
        result = reducer.gaussian_filter(gray_image, kernel_size=(3, 3))
        assert result.shape == gray_image.shape

    def test_custom_sigma(self, reducer, gray_image):
        result = reducer.gaussian_filter(gray_image, sigma_x=1.5, sigma_y=1.5)
        assert result.shape == gray_image.shape

    def test_large_kernel(self, reducer, gray_image):
        result = reducer.gaussian_filter(gray_image, kernel_size=(11, 11))
        assert result.shape == gray_image.shape

    def test_smoothing_reduces_variance(self, reducer, noisy_image):
        """Gaussian blur should reduce pixel variance."""
        result = reducer.gaussian_filter(noisy_image)
        assert result.var() < noisy_image.var()

    # --- Invalid inputs -----------------------------------------------

    def test_none_raises(self, reducer):
        with pytest.raises(InvalidImageError):
            reducer.gaussian_filter(None)

    def test_non_array_raises(self, reducer):
        with pytest.raises(InvalidImageError):
            reducer.gaussian_filter("bad input")

    def test_empty_array_raises(self, reducer):
        with pytest.raises(InvalidImageError):
            reducer.gaussian_filter(np.array([], dtype=np.uint8))

    def test_wrong_dtype_raises(self, reducer):
        img = np.zeros((60, 80, 3), dtype=np.float32)
        with pytest.raises(InvalidImageError):
            reducer.gaussian_filter(img)

    def test_1d_array_raises(self, reducer):
        with pytest.raises(InvalidImageError):
            reducer.gaussian_filter(np.zeros(80, dtype=np.uint8))

    def test_even_kernel_raises(self, reducer, gray_image):
        with pytest.raises(InvalidKernelSizeError):
            reducer.gaussian_filter(gray_image, kernel_size=(4, 4))

    def test_zero_kernel_raises(self, reducer, gray_image):
        with pytest.raises(InvalidKernelSizeError):
            reducer.gaussian_filter(gray_image, kernel_size=(0, 0))

    def test_negative_kernel_raises(self, reducer, gray_image):
        with pytest.raises(InvalidKernelSizeError):
            reducer.gaussian_filter(gray_image, kernel_size=(-1, -1))

    def test_non_tuple_kernel_raises(self, reducer, gray_image):
        with pytest.raises(InvalidKernelSizeError):
            reducer.gaussian_filter(gray_image, kernel_size=5)

    def test_negative_sigma_x_raises(self, reducer, gray_image):
        with pytest.raises(InvalidParameterError):
            reducer.gaussian_filter(gray_image, sigma_x=-1.0)

    def test_negative_sigma_y_raises(self, reducer, gray_image):
        with pytest.raises(InvalidParameterError):
            reducer.gaussian_filter(gray_image, sigma_y=-1.0)

    def test_different_kernels_produce_different_outputs(self, reducer, noisy_image):
        result_3 = reducer.gaussian_filter(noisy_image, kernel_size=(3, 3))
        result_9 = reducer.gaussian_filter(noisy_image, kernel_size=(9, 9))
        # Larger kernel → more smoothing → greater difference from original
        diff_3 = np.abs(result_3.astype(int) - noisy_image.astype(int)).mean()
        diff_9 = np.abs(result_9.astype(int) - noisy_image.astype(int)).mean()
        assert diff_9 >= diff_3


# ---------------------------------------------------------------------------
# TestMedianFilter
# ---------------------------------------------------------------------------

class TestMedianFilter:

    def test_returns_ndarray(self, reducer, bgr_image):
        result = reducer.median_filter(bgr_image)
        assert isinstance(result, np.ndarray)

    def test_shape_preserved_color(self, reducer, bgr_image):
        result = reducer.median_filter(bgr_image)
        assert result.shape == bgr_image.shape

    def test_shape_preserved_gray(self, reducer, gray_image):
        result = reducer.median_filter(gray_image)
        assert result.shape == gray_image.shape

    def test_dtype_uint8(self, reducer, bgr_image):
        result = reducer.median_filter(bgr_image)
        assert result.dtype == np.uint8

    def test_original_unchanged(self, reducer, bgr_image):
        original = bgr_image.copy()
        reducer.median_filter(bgr_image)
        np.testing.assert_array_equal(bgr_image, original)

    def test_custom_kernel_size(self, reducer, gray_image):
        result = reducer.median_filter(gray_image, kernel_size=7)
        assert result.shape == gray_image.shape

    def test_removes_salt_pepper(self, reducer, noisy_image):
        """Median filter should remove most salt-and-pepper pixels."""
        result = reducer.median_filter(noisy_image, kernel_size=5)
        # Uniform base was 128; median should bring most pixels back toward 128
        close_to_128 = np.abs(result.astype(int) - 128) < 50
        assert close_to_128.mean() > 0.90

    def test_kernel_size_1(self, reducer, gray_image):
        """Kernel of 1 is a no-op — output should equal input."""
        result = reducer.median_filter(gray_image, kernel_size=1)
        np.testing.assert_array_equal(result, gray_image)

    # --- Invalid inputs -----------------------------------------------

    def test_none_raises(self, reducer):
        with pytest.raises(InvalidImageError):
            reducer.median_filter(None)

    def test_non_array_raises(self, reducer):
        with pytest.raises(InvalidImageError):
            reducer.median_filter(42)

    def test_empty_array_raises(self, reducer):
        with pytest.raises(InvalidImageError):
            reducer.median_filter(np.array([], dtype=np.uint8))

    def test_wrong_dtype_raises(self, reducer):
        img = np.zeros((60, 80), dtype=np.uint16)
        with pytest.raises(InvalidImageError):
            reducer.median_filter(img)

    def test_even_kernel_raises(self, reducer, gray_image):
        with pytest.raises(InvalidKernelSizeError):
            reducer.median_filter(gray_image, kernel_size=4)

    def test_zero_kernel_raises(self, reducer, gray_image):
        with pytest.raises(InvalidKernelSizeError):
            reducer.median_filter(gray_image, kernel_size=0)

    def test_negative_kernel_raises(self, reducer, gray_image):
        with pytest.raises(InvalidKernelSizeError):
            reducer.median_filter(gray_image, kernel_size=-3)

    def test_float_kernel_raises(self, reducer, gray_image):
        with pytest.raises(InvalidKernelSizeError):
            reducer.median_filter(gray_image, kernel_size=5.0)

    def test_oversized_kernel_raises(self, reducer, gray_image):
        """Kernel larger than MAX_KERNEL_SIZE should be rejected."""
        from src.preprocessing.preprocessing_config import MAX_KERNEL_SIZE
        oversized = MAX_KERNEL_SIZE + 2
        if oversized % 2 == 0:
            oversized += 1
        with pytest.raises(InvalidKernelSizeError):
            reducer.median_filter(gray_image, kernel_size=oversized)

    def test_different_kernels_produce_different_outputs(self, reducer, noisy_image):
        r3 = reducer.median_filter(noisy_image, kernel_size=3)
        r7 = reducer.median_filter(noisy_image, kernel_size=7)
        assert not np.array_equal(r3, r7)
