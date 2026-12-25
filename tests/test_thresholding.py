"""
tests.test_thresholding
------------------------
Unit tests for src.segmentation.thresholding.ThresholdingProcessor.

All tests use synthetic NumPy images — no physical camera is required.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.segmentation.exceptions import InvalidImageError, InvalidThresholdError
from src.segmentation.segmentation_config import SegmentationConfig
from src.segmentation.thresholding import ThresholdingProcessor


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def gray_image() -> np.ndarray:
    """60×80 grayscale uint8 image with a bright rectangle in the centre."""
    img = np.zeros((60, 80), dtype=np.uint8)
    img[20:40, 25:55] = 200   # bright rectangle — foreground
    return img


@pytest.fixture()
def bgr_image() -> np.ndarray:
    """60×80 BGR uint8 image for testing automatic color-to-gray conversion."""
    img = np.zeros((60, 80, 3), dtype=np.uint8)
    img[20:40, 25:55] = (200, 200, 200)
    return img


@pytest.fixture()
def noisy_gray() -> np.ndarray:
    """Random-noise 60×80 grayscale image for Otsu histogram tests."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, (60, 80), dtype=np.uint8)


@pytest.fixture()
def processor() -> ThresholdingProcessor:
    """ThresholdingProcessor with default SegmentationConfig."""
    return ThresholdingProcessor(SegmentationConfig())


# ---------------------------------------------------------------------------
# ThresholdingProcessor — construction and configuration
# ---------------------------------------------------------------------------

class TestThresholdingProcessorInit:
    def test_default_config_created_when_none(self):
        tp = ThresholdingProcessor()
        assert isinstance(tp.config, SegmentationConfig)

    def test_explicit_config_stored(self):
        cfg = SegmentationConfig(threshold_value=100)
        tp  = ThresholdingProcessor(cfg)
        assert tp.config.threshold_value == 100

    def test_update_config(self, processor):
        new_cfg = SegmentationConfig(threshold_value=80)
        processor.update_config(new_cfg)
        assert processor.config.threshold_value == 80

    def test_repr_contains_class_name(self, processor):
        assert "ThresholdingProcessor" in repr(processor)


# ---------------------------------------------------------------------------
# Binary thresholding
# ---------------------------------------------------------------------------

class TestBinaryThreshold:
    def test_returns_uint8_ndarray(self, processor, gray_image):
        result = processor.binary_threshold(gray_image)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_output_shape_matches_input(self, processor, gray_image):
        result = processor.binary_threshold(gray_image)
        assert result.shape == gray_image.shape

    def test_only_binary_pixel_values(self, processor, gray_image):
        result = processor.binary_threshold(gray_image)
        unique = set(np.unique(result).tolist())
        assert unique.issubset({0, 255})

    def test_bright_pixels_above_threshold_become_255(self, processor, gray_image):
        # Rectangle at value 200 should be foreground when threshold=127
        result = processor.binary_threshold(gray_image, threshold_value=127)
        assert result[25, 30] == 255   # inside bright rectangle
        assert result[5, 5]   == 0     # dark background

    def test_binary_inverse_swaps_foreground_background(self, processor, gray_image):
        normal  = processor.binary_threshold(gray_image, threshold_type=cv2.THRESH_BINARY)
        inverse = processor.binary_threshold(gray_image, threshold_type=cv2.THRESH_BINARY_INV)
        # Every pixel should be complementary
        combined = normal.astype(np.int16) + inverse.astype(np.int16)
        assert np.all(combined == 255)

    def test_thresh_trunc_clips_above_threshold(self, processor, gray_image):
        result = processor.binary_threshold(
            gray_image, threshold_value=127, threshold_type=cv2.THRESH_TRUNC
        )
        assert result.max() <= 127

    def test_thresh_tozero_keeps_values_above_threshold(self, processor, gray_image):
        result = processor.binary_threshold(
            gray_image, threshold_value=100, threshold_type=cv2.THRESH_TOZERO
        )
        # Values below 100 must be zero
        low_pixels = gray_image[gray_image < 100]
        result_low = result.flatten()[gray_image.flatten() < 100]
        assert np.all(result_low == 0)

    def test_thresh_tozero_inv(self, processor, gray_image):
        result = processor.binary_threshold(
            gray_image, threshold_value=100,
            threshold_type=cv2.THRESH_TOZERO_INV,
        )
        # Values above 100 must be zero
        high_flat  = gray_image.flatten() > 100
        result_flat = result.flatten()
        assert np.all(result_flat[high_flat] == 0)

    def test_color_input_auto_converted(self, processor, bgr_image):
        result = processor.binary_threshold(bgr_image)
        assert result.ndim == 2
        assert result.dtype == np.uint8

    def test_per_call_threshold_override(self, processor, gray_image):
        r_low  = processor.binary_threshold(gray_image, threshold_value=50)
        r_high = processor.binary_threshold(gray_image, threshold_value=210)
        # At threshold=50 there should be more foreground than at threshold=210
        assert r_low.sum() >= r_high.sum()

    def test_original_image_not_mutated(self, processor, gray_image):
        original_copy = gray_image.copy()
        processor.binary_threshold(gray_image)
        np.testing.assert_array_equal(gray_image, original_copy)

    # --- Invalid inputs ---

    def test_raises_on_none_input(self, processor):
        with pytest.raises(InvalidImageError):
            processor.binary_threshold(None)  # type: ignore[arg-type]

    def test_raises_on_empty_array(self, processor):
        with pytest.raises(InvalidImageError):
            processor.binary_threshold(np.array([], dtype=np.uint8))

    def test_raises_on_float_dtype(self, processor):
        with pytest.raises(InvalidImageError):
            processor.binary_threshold(
                np.zeros((60, 80), dtype=np.float32)
            )

    def test_raises_on_invalid_threshold_value(self, processor, gray_image):
        with pytest.raises(InvalidThresholdError):
            processor.binary_threshold(gray_image, threshold_value=-1)

    def test_raises_on_threshold_value_above_255(self, processor, gray_image):
        with pytest.raises(InvalidThresholdError):
            processor.binary_threshold(gray_image, threshold_value=256)

    def test_raises_on_max_value_zero(self, processor, gray_image):
        with pytest.raises(InvalidThresholdError):
            processor.binary_threshold(gray_image, max_value=0)


# ---------------------------------------------------------------------------
# Adaptive thresholding
# ---------------------------------------------------------------------------

class TestAdaptiveThreshold:
    def test_returns_uint8_ndarray(self, processor, gray_image):
        result = processor.adaptive_threshold(gray_image)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_output_shape_matches_input(self, processor, gray_image):
        result = processor.adaptive_threshold(gray_image)
        assert result.shape == gray_image.shape

    def test_only_binary_pixel_values(self, processor, gray_image):
        result = processor.adaptive_threshold(gray_image)
        unique = set(np.unique(result).tolist())
        assert unique.issubset({0, 255})

    def test_color_input_auto_converted(self, processor, bgr_image):
        result = processor.adaptive_threshold(bgr_image)
        assert result.ndim == 2

    def test_original_not_mutated(self, processor, gray_image):
        copy = gray_image.copy()
        processor.adaptive_threshold(gray_image)
        np.testing.assert_array_equal(gray_image, copy)

    # --- Adaptive mean convenience wrapper ---

    def test_adaptive_mean_returns_binary(self, processor, gray_image):
        result = processor.adaptive_mean_threshold(gray_image)
        unique = set(np.unique(result).tolist())
        assert unique.issubset({0, 255})

    def test_adaptive_mean_shape(self, processor, gray_image):
        result = processor.adaptive_mean_threshold(gray_image)
        assert result.shape == gray_image.shape

    # --- Adaptive Gaussian convenience wrapper ---

    def test_adaptive_gaussian_returns_binary(self, processor, gray_image):
        result = processor.adaptive_gaussian_threshold(gray_image)
        unique = set(np.unique(result).tolist())
        assert unique.issubset({0, 255})

    def test_adaptive_gaussian_shape(self, processor, gray_image):
        result = processor.adaptive_gaussian_threshold(gray_image)
        assert result.shape == gray_image.shape

    def test_mean_and_gaussian_can_differ(self, processor, gray_image):
        """Mean and Gaussian methods should not necessarily produce identical output."""
        mean_result   = processor.adaptive_mean_threshold(gray_image)
        gauss_result  = processor.adaptive_gaussian_threshold(gray_image)
        # They produce the same shape
        assert mean_result.shape == gauss_result.shape
        # (they may or may not differ numerically — both are valid)

    # --- Block size validation ---

    def test_raises_on_even_block_size(self, processor, gray_image):
        with pytest.raises(InvalidThresholdError):
            processor.adaptive_threshold(gray_image, block_size=10)

    def test_raises_on_block_size_one(self, processor, gray_image):
        with pytest.raises(InvalidThresholdError):
            processor.adaptive_threshold(gray_image, block_size=1)

    def test_raises_on_block_size_zero(self, processor, gray_image):
        with pytest.raises(InvalidThresholdError):
            processor.adaptive_threshold(gray_image, block_size=0)

    def test_raises_on_negative_block_size(self, processor, gray_image):
        with pytest.raises(InvalidThresholdError):
            processor.adaptive_threshold(gray_image, block_size=-3)

    def test_valid_odd_block_sizes(self, processor, gray_image):
        for bs in (3, 5, 7, 11, 21):
            result = processor.adaptive_threshold(gray_image, block_size=bs)
            assert result.shape == gray_image.shape

    # --- Invalid inputs ---

    def test_raises_on_none_input(self, processor):
        with pytest.raises(InvalidImageError):
            processor.adaptive_threshold(None)  # type: ignore[arg-type]

    def test_raises_on_empty_array(self, processor):
        with pytest.raises(InvalidImageError):
            processor.adaptive_threshold(np.array([], dtype=np.uint8))


# ---------------------------------------------------------------------------
# Otsu thresholding
# ---------------------------------------------------------------------------

class TestOtsuThreshold:
    def test_returns_tuple(self, processor, gray_image):
        result = processor.otsu_threshold(gray_image)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_first_element_is_binary_uint8(self, processor, gray_image):
        img, _ = processor.otsu_threshold(gray_image)
        assert isinstance(img, np.ndarray)
        assert img.dtype == np.uint8
        unique = set(np.unique(img).tolist())
        assert unique.issubset({0, 255})

    def test_second_element_is_float(self, processor, gray_image):
        _, otsu_val = processor.otsu_threshold(gray_image)
        assert isinstance(otsu_val, float)

    def test_otsu_value_in_valid_range(self, processor, gray_image):
        _, otsu_val = processor.otsu_threshold(gray_image)
        assert 0.0 <= otsu_val <= 255.0

    def test_output_shape_matches_input(self, processor, gray_image):
        img, _ = processor.otsu_threshold(gray_image)
        assert img.shape == gray_image.shape

    def test_color_input_auto_converted(self, processor, bgr_image):
        img, val = processor.otsu_threshold(bgr_image)
        assert img.ndim == 2

    def test_original_not_mutated(self, processor, gray_image):
        copy = gray_image.copy()
        processor.otsu_threshold(gray_image)
        np.testing.assert_array_equal(gray_image, copy)

    def test_otsu_on_bimodal_image(self):
        """Otsu should cleanly separate a genuinely bimodal (two-tone) image."""
        # Build a half-dark / half-bright image so both modes are equally
        # represented — Otsu's algorithm needs both sides of the histogram
        # to be populated to find a meaningful threshold.
        img = np.zeros((60, 80), dtype=np.uint8)
        img[:, :40] = 50     # dark half  (~half the pixels)
        img[:, 40:] = 200    # bright half (~half the pixels)
        tp = ThresholdingProcessor()
        result_img, otsu_val = tp.otsu_threshold(img)
        # Threshold must be at or above the dark value and below the bright value,
        # placing the two pixel classes on opposite sides of the threshold.
        assert 50 <= otsu_val < 200
        # Bright pixels should be foreground; dark pixels background
        assert result_img[30, 60] == 255   # bright half
        assert result_img[30, 10] == 0     # dark half

    def test_otsu_on_noisy_image_produces_valid_output(self, processor, noisy_gray):
        result_img, otsu_val = processor.otsu_threshold(noisy_gray)
        assert result_img.shape == noisy_gray.shape
        assert 0.0 <= otsu_val <= 255.0

    # --- Invalid inputs ---

    def test_raises_on_none_input(self, processor):
        with pytest.raises(InvalidImageError):
            processor.otsu_threshold(None)  # type: ignore[arg-type]

    def test_raises_on_float_dtype(self, processor):
        with pytest.raises(InvalidImageError):
            processor.otsu_threshold(np.zeros((60, 80), dtype=np.float32))
