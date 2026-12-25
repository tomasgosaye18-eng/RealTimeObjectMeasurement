"""
tests.test_color_converter
---------------------------
Comprehensive tests for src.preprocessing.color_converter.ColorConverter.

All tests use NumPy-generated arrays; no physical camera or image file
is required.
"""

import numpy as np
import pytest

from src.preprocessing.color_converter import ColorConverter
from src.preprocessing.exceptions import ColorConversionError, InvalidImageError


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def converter() -> ColorConverter:
    return ColorConverter()


@pytest.fixture
def bgr_image() -> np.ndarray:
    """Small 10×8 BGR uint8 image with distinct channel values."""
    img = np.zeros((8, 10, 3), dtype=np.uint8)
    img[:, :, 0] = 50   # B
    img[:, :, 1] = 100  # G
    img[:, :, 2] = 150  # R
    return img


@pytest.fixture
def rgb_image() -> np.ndarray:
    """Small 10×8 RGB uint8 image."""
    img = np.zeros((8, 10, 3), dtype=np.uint8)
    img[:, :, 0] = 150  # R
    img[:, :, 1] = 100  # G
    img[:, :, 2] = 50   # B
    return img


@pytest.fixture
def gray_image() -> np.ndarray:
    """Small 10×8 grayscale uint8 image."""
    return np.full((8, 10), 128, dtype=np.uint8)


# ---------------------------------------------------------------------------
# TestToGrayscale
# ---------------------------------------------------------------------------

class TestToGrayscale:

    def test_bgr_to_grayscale_returns_2d(self, converter, bgr_image):
        result = converter.to_grayscale(bgr_image)
        assert result.ndim == 2

    def test_bgr_to_grayscale_dtype_uint8(self, converter, bgr_image):
        result = converter.to_grayscale(bgr_image)
        assert result.dtype == np.uint8

    def test_bgr_to_grayscale_shape(self, converter, bgr_image):
        result = converter.to_grayscale(bgr_image)
        assert result.shape == (8, 10)

    def test_rgb_to_grayscale_via_flag(self, converter, rgb_image):
        result = converter.to_grayscale(rgb_image, source_is_rgb=True)
        assert result.ndim == 2
        assert result.dtype == np.uint8

    def test_already_grayscale_raises(self, converter, gray_image):
        with pytest.raises(ColorConversionError, match="grayscale"):
            converter.to_grayscale(gray_image)

    def test_original_unchanged(self, converter, bgr_image):
        original = bgr_image.copy()
        converter.to_grayscale(bgr_image)
        np.testing.assert_array_equal(bgr_image, original)

    def test_none_raises(self, converter):
        with pytest.raises(InvalidImageError):
            converter.to_grayscale(None)

    def test_non_array_raises(self, converter):
        with pytest.raises(InvalidImageError):
            converter.to_grayscale("not an image")

    def test_empty_array_raises(self, converter):
        with pytest.raises(InvalidImageError):
            converter.to_grayscale(np.array([], dtype=np.uint8))

    def test_wrong_dtype_raises(self, converter):
        img = np.zeros((8, 10, 3), dtype=np.float32)
        with pytest.raises(InvalidImageError):
            converter.to_grayscale(img)

    def test_1d_array_raises(self, converter):
        with pytest.raises(InvalidImageError):
            converter.to_grayscale(np.zeros(10, dtype=np.uint8))

    def test_4d_array_raises(self, converter):
        with pytest.raises(InvalidImageError):
            converter.to_grayscale(np.zeros((2, 8, 10, 3), dtype=np.uint8))

    def test_wrong_channel_count_raises(self, converter):
        img = np.zeros((8, 10, 4), dtype=np.uint8)   # BGRA not supported
        with pytest.raises((InvalidImageError, ColorConversionError)):
            converter.to_grayscale(img)

    def test_large_image(self, converter):
        img = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        result = converter.to_grayscale(img)
        assert result.shape == (480, 640)
        assert result.dtype == np.uint8

    def test_single_pixel_image(self, converter):
        img = np.array([[[100, 150, 200]]], dtype=np.uint8)
        result = converter.to_grayscale(img)
        assert result.shape == (1, 1)


# ---------------------------------------------------------------------------
# TestBgrToRgb
# ---------------------------------------------------------------------------

class TestBgrToRgb:

    def test_returns_3d(self, converter, bgr_image):
        result = converter.bgr_to_rgb(bgr_image)
        assert result.ndim == 3

    def test_shape_preserved(self, converter, bgr_image):
        result = converter.bgr_to_rgb(bgr_image)
        assert result.shape == bgr_image.shape

    def test_dtype_preserved(self, converter, bgr_image):
        result = converter.bgr_to_rgb(bgr_image)
        assert result.dtype == np.uint8

    def test_channels_swapped(self, converter, bgr_image):
        # BGR (50, 100, 150) → RGB should give (150, 100, 50)
        result = converter.bgr_to_rgb(bgr_image)
        assert result[0, 0, 0] == 150  # R
        assert result[0, 0, 1] == 100  # G
        assert result[0, 0, 2] == 50   # B

    def test_original_unchanged(self, converter, bgr_image):
        original = bgr_image.copy()
        converter.bgr_to_rgb(bgr_image)
        np.testing.assert_array_equal(bgr_image, original)

    def test_grayscale_input_raises(self, converter, gray_image):
        with pytest.raises(ColorConversionError):
            converter.bgr_to_rgb(gray_image)

    def test_none_raises(self, converter):
        with pytest.raises(InvalidImageError):
            converter.bgr_to_rgb(None)

    def test_round_trip(self, converter, bgr_image):
        """BGR → RGB → BGR should recover the original."""
        rgb = converter.bgr_to_rgb(bgr_image)
        recovered = converter.rgb_to_bgr(rgb)
        np.testing.assert_array_equal(recovered, bgr_image)


# ---------------------------------------------------------------------------
# TestRgbToBgr
# ---------------------------------------------------------------------------

class TestRgbToBgr:

    def test_returns_3d(self, converter, rgb_image):
        result = converter.rgb_to_bgr(rgb_image)
        assert result.ndim == 3

    def test_shape_preserved(self, converter, rgb_image):
        result = converter.rgb_to_bgr(rgb_image)
        assert result.shape == rgb_image.shape

    def test_dtype_preserved(self, converter, rgb_image):
        result = converter.rgb_to_bgr(rgb_image)
        assert result.dtype == np.uint8

    def test_channels_swapped(self, converter, rgb_image):
        # RGB (150, 100, 50) → BGR should give (50, 100, 150)
        result = converter.rgb_to_bgr(rgb_image)
        assert result[0, 0, 0] == 50   # B
        assert result[0, 0, 1] == 100  # G
        assert result[0, 0, 2] == 150  # R

    def test_grayscale_input_raises(self, converter, gray_image):
        with pytest.raises(ColorConversionError):
            converter.rgb_to_bgr(gray_image)

    def test_none_raises(self, converter):
        with pytest.raises(InvalidImageError):
            converter.rgb_to_bgr(None)

    def test_round_trip(self, converter, rgb_image):
        bgr = converter.rgb_to_bgr(rgb_image)
        recovered = converter.bgr_to_rgb(bgr)
        np.testing.assert_array_equal(recovered, rgb_image)


# ---------------------------------------------------------------------------
# TestGrayscaleToBgr
# ---------------------------------------------------------------------------

class TestGrayscaleToBgr:

    def test_returns_3d(self, converter, gray_image):
        result = converter.grayscale_to_bgr(gray_image)
        assert result.ndim == 3

    def test_shape_has_3_channels(self, converter, gray_image):
        result = converter.grayscale_to_bgr(gray_image)
        assert result.shape == (8, 10, 3)

    def test_dtype_uint8(self, converter, gray_image):
        result = converter.grayscale_to_bgr(gray_image)
        assert result.dtype == np.uint8

    def test_all_channels_equal(self, converter, gray_image):
        result = converter.grayscale_to_bgr(gray_image)
        np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])
        np.testing.assert_array_equal(result[:, :, 1], result[:, :, 2])

    def test_pixel_value_preserved(self, converter, gray_image):
        result = converter.grayscale_to_bgr(gray_image)
        assert result[0, 0, 0] == 128

    def test_color_input_raises(self, converter, bgr_image):
        with pytest.raises(ColorConversionError):
            converter.grayscale_to_bgr(bgr_image)

    def test_none_raises(self, converter):
        with pytest.raises(InvalidImageError):
            converter.grayscale_to_bgr(None)

    def test_original_unchanged(self, converter, gray_image):
        original = gray_image.copy()
        converter.grayscale_to_bgr(gray_image)
        np.testing.assert_array_equal(gray_image, original)


# ---------------------------------------------------------------------------
# TestConvenienceWrappers
# ---------------------------------------------------------------------------

class TestConvenienceWrappers:

    def test_bgr_to_grayscale(self, converter, bgr_image):
        result = converter.bgr_to_grayscale(bgr_image)
        assert result.ndim == 2
        assert result.dtype == np.uint8

    def test_rgb_to_grayscale(self, converter, rgb_image):
        result = converter.rgb_to_grayscale(rgb_image)
        assert result.ndim == 2
        assert result.dtype == np.uint8

    def test_bgr_and_rgb_differ(self, converter, bgr_image):
        """BGR→Gray and RGB→Gray on the same pixel layout should give different results."""
        # Reinterpret bgr_image as RGB (same bytes, different semantic)
        gray_bgr = converter.bgr_to_grayscale(bgr_image)
        gray_rgb = converter.rgb_to_grayscale(bgr_image)
        # Channel order differs so luminance values differ
        assert not np.array_equal(gray_bgr, gray_rgb)
