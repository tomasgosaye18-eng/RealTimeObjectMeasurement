"""
tests.test_morphological_operations
-------------------------------------
Unit tests for src.segmentation.morphological_operations.MorphologicalProcessor.

All tests use synthetic NumPy images — no physical camera is required.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.segmentation.exceptions import InvalidImageError, InvalidKernelError
from src.segmentation.morphological_operations import MorphologicalProcessor
from src.segmentation.segmentation_config import SegmentationConfig


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def binary_mask() -> np.ndarray:
    """
    60×80 binary uint8 mask with a 20×30 foreground rectangle and a few
    isolated noise pixels.
    """
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[20:40, 25:55] = 255    # main foreground blob
    mask[5, 5]  = 255            # isolated noise pixel
    mask[55, 75] = 255           # isolated noise pixel
    return mask


@pytest.fixture()
def holey_mask() -> np.ndarray:
    """60×80 binary mask with a large foreground block containing small holes."""
    mask = np.full((60, 80), 255, dtype=np.uint8)
    mask[25:35, 30:50] = 0    # interior hole
    mask[:5, :]  = 0           # background border
    mask[-5:, :] = 0
    mask[:, :5]  = 0
    mask[:, -5:] = 0
    return mask


@pytest.fixture()
def processor() -> MorphologicalProcessor:
    """MorphologicalProcessor with default config."""
    return MorphologicalProcessor(SegmentationConfig())


# ---------------------------------------------------------------------------
# Construction and configuration
# ---------------------------------------------------------------------------

class TestMorphologicalProcessorInit:
    def test_default_config_created_when_none(self):
        mp = MorphologicalProcessor()
        assert isinstance(mp.config, SegmentationConfig)

    def test_explicit_config_stored(self):
        cfg = SegmentationConfig(morph_kernel_width=7, morph_kernel_height=7)
        mp  = MorphologicalProcessor(cfg)
        assert mp.config.morph_kernel_width == 7

    def test_kernel_cache_starts_empty(self, processor):
        assert len(processor._kernel_cache) == 0

    def test_update_config(self, processor):
        new_cfg = SegmentationConfig(morph_kernel_width=3, morph_kernel_height=3)
        processor.update_config(new_cfg)
        assert processor.config.morph_kernel_width == 3

    def test_repr_contains_class_name(self, processor):
        assert "MorphologicalProcessor" in repr(processor)


# ---------------------------------------------------------------------------
# Kernel caching
# ---------------------------------------------------------------------------

class TestKernelCache:
    def test_kernel_built_on_first_use(self, processor, binary_mask):
        processor.erode(binary_mask)
        assert len(processor._kernel_cache) == 1

    def test_same_key_reuses_cached_kernel(self, processor, binary_mask):
        processor.erode(binary_mask)
        processor.erode(binary_mask)
        # Still only one unique kernel in cache
        assert len(processor._kernel_cache) == 1

    def test_different_kernel_sizes_create_separate_cache_entries(
        self, processor, binary_mask
    ):
        processor.erode(binary_mask, kernel_width=3, kernel_height=3)
        processor.erode(binary_mask, kernel_width=5, kernel_height=5)
        assert len(processor._kernel_cache) == 2

    def test_clear_kernel_cache(self, processor, binary_mask):
        processor.erode(binary_mask)
        processor.clear_kernel_cache()
        assert len(processor._kernel_cache) == 0


# ---------------------------------------------------------------------------
# Erosion
# ---------------------------------------------------------------------------

class TestErode:
    def test_returns_uint8_ndarray(self, processor, binary_mask):
        result = processor.erode(binary_mask)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_output_shape_matches_input(self, processor, binary_mask):
        result = processor.erode(binary_mask)
        assert result.shape == binary_mask.shape

    def test_foreground_region_shrinks(self, processor, binary_mask):
        result = processor.erode(binary_mask)
        assert result.sum() <= binary_mask.sum()

    def test_isolated_noise_pixels_removed(self, processor, binary_mask):
        """Single-pixel noise should be eroded away by a 5×5 kernel."""
        result = processor.erode(binary_mask, kernel_width=5, kernel_height=5)
        assert result[5, 5] == 0
        assert result[55, 75] == 0

    def test_multiple_iterations_increase_erosion(self, processor, binary_mask):
        r1 = processor.erode(binary_mask, iterations=1)
        r3 = processor.erode(binary_mask, iterations=3)
        assert r3.sum() <= r1.sum()

    def test_original_not_mutated(self, processor, binary_mask):
        copy = binary_mask.copy()
        processor.erode(binary_mask)
        np.testing.assert_array_equal(binary_mask, copy)

    def test_raises_on_none_input(self, processor):
        with pytest.raises(InvalidImageError):
            processor.erode(None)  # type: ignore[arg-type]

    def test_raises_on_zero_kernel_width(self, processor, binary_mask):
        with pytest.raises(InvalidKernelError):
            processor.erode(binary_mask, kernel_width=0)

    def test_raises_on_zero_kernel_height(self, processor, binary_mask):
        with pytest.raises(InvalidKernelError):
            processor.erode(binary_mask, kernel_height=0)

    def test_raises_on_zero_iterations(self, processor, binary_mask):
        with pytest.raises(InvalidKernelError):
            processor.erode(binary_mask, iterations=0)

    def test_raises_on_invalid_kernel_shape(self, processor, binary_mask):
        with pytest.raises(InvalidKernelError):
            processor.erode(binary_mask, kernel_shape=99)


# ---------------------------------------------------------------------------
# Dilation
# ---------------------------------------------------------------------------

class TestDilate:
    def test_returns_uint8_ndarray(self, processor, binary_mask):
        result = processor.dilate(binary_mask)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_output_shape_matches_input(self, processor, binary_mask):
        result = processor.dilate(binary_mask)
        assert result.shape == binary_mask.shape

    def test_foreground_region_expands(self, processor, binary_mask):
        """Dilation should expand foreground so sum increases or stays same."""
        result = processor.dilate(binary_mask)
        assert result.sum() >= binary_mask.sum()

    def test_multiple_iterations_increase_dilation(self, processor, binary_mask):
        r1 = processor.dilate(binary_mask, iterations=1)
        r3 = processor.dilate(binary_mask, iterations=3)
        assert r3.sum() >= r1.sum()

    def test_original_not_mutated(self, processor, binary_mask):
        copy = binary_mask.copy()
        processor.dilate(binary_mask)
        np.testing.assert_array_equal(binary_mask, copy)

    def test_raises_on_none_input(self, processor):
        with pytest.raises(InvalidImageError):
            processor.dilate(None)  # type: ignore[arg-type]

    def test_raises_on_negative_kernel_width(self, processor, binary_mask):
        with pytest.raises(InvalidKernelError):
            processor.dilate(binary_mask, kernel_width=-1)

    def test_raises_on_zero_iterations(self, processor, binary_mask):
        with pytest.raises(InvalidKernelError):
            processor.dilate(binary_mask, iterations=0)


# ---------------------------------------------------------------------------
# Morphological Opening
# ---------------------------------------------------------------------------

class TestOpening:
    def test_returns_uint8_ndarray(self, processor, binary_mask):
        result = processor.opening(binary_mask)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_output_shape_matches_input(self, processor, binary_mask):
        result = processor.opening(binary_mask)
        assert result.shape == binary_mask.shape

    def test_isolated_noise_removed(self, processor, binary_mask):
        """Opening with a 5×5 kernel should remove single-pixel noise blobs."""
        result = processor.opening(binary_mask, kernel_width=5, kernel_height=5)
        assert result[5, 5]  == 0
        assert result[55, 75] == 0

    def test_large_foreground_preserved(self, processor, binary_mask):
        """The main 20×30 rectangle should survive a small kernel opening."""
        result = processor.opening(binary_mask, kernel_width=3, kernel_height=3)
        # Centre of main rectangle should still be foreground
        assert result[30, 40] == 255

    def test_foreground_does_not_increase(self, processor, binary_mask):
        """Opening can only reduce or maintain foreground area."""
        result = processor.opening(binary_mask)
        assert result.sum() <= binary_mask.sum()

    def test_original_not_mutated(self, processor, binary_mask):
        copy = binary_mask.copy()
        processor.opening(binary_mask)
        np.testing.assert_array_equal(binary_mask, copy)

    def test_raises_on_none_input(self, processor):
        with pytest.raises(InvalidImageError):
            processor.opening(None)  # type: ignore[arg-type]

    def test_raises_on_invalid_kernel_width(self, processor, binary_mask):
        with pytest.raises(InvalidKernelError):
            processor.opening(binary_mask, kernel_width=0)


# ---------------------------------------------------------------------------
# Morphological Closing
# ---------------------------------------------------------------------------

class TestClosing:
    def test_returns_uint8_ndarray(self, processor, holey_mask):
        result = processor.closing(holey_mask)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_output_shape_matches_input(self, processor, holey_mask):
        result = processor.closing(holey_mask)
        assert result.shape == holey_mask.shape

    def test_foreground_does_not_decrease(self, processor, holey_mask):
        """Closing can only increase or maintain foreground area."""
        result = processor.closing(holey_mask)
        assert result.sum() >= holey_mask.sum()

    def test_original_not_mutated(self, processor, holey_mask):
        copy = holey_mask.copy()
        processor.closing(holey_mask)
        np.testing.assert_array_equal(holey_mask, copy)

    def test_raises_on_none_input(self, processor):
        with pytest.raises(InvalidImageError):
            processor.closing(None)  # type: ignore[arg-type]

    def test_raises_on_zero_kernel_height(self, processor, holey_mask):
        with pytest.raises(InvalidKernelError):
            processor.closing(holey_mask, kernel_height=0)

    def test_raises_on_zero_iterations(self, processor, holey_mask):
        with pytest.raises(InvalidKernelError):
            processor.closing(holey_mask, iterations=0)


# ---------------------------------------------------------------------------
# Different kernel shapes
# ---------------------------------------------------------------------------

class TestKernelShapes:
    @pytest.mark.parametrize("shape", [
        cv2.MORPH_RECT,
        cv2.MORPH_ELLIPSE,
        cv2.MORPH_CROSS,
    ])
    def test_erode_all_shapes(self, processor, binary_mask, shape):
        result = processor.erode(binary_mask, kernel_shape=shape)
        assert result.shape == binary_mask.shape
        assert result.dtype == np.uint8

    @pytest.mark.parametrize("shape", [
        cv2.MORPH_RECT,
        cv2.MORPH_ELLIPSE,
        cv2.MORPH_CROSS,
    ])
    def test_dilate_all_shapes(self, processor, binary_mask, shape):
        result = processor.dilate(binary_mask, kernel_shape=shape)
        assert result.shape == binary_mask.shape

    @pytest.mark.parametrize("shape", [
        cv2.MORPH_RECT,
        cv2.MORPH_ELLIPSE,
        cv2.MORPH_CROSS,
    ])
    def test_opening_all_shapes(self, processor, binary_mask, shape):
        result = processor.opening(binary_mask, kernel_shape=shape)
        assert result.shape == binary_mask.shape

    @pytest.mark.parametrize("shape", [
        cv2.MORPH_RECT,
        cv2.MORPH_ELLIPSE,
        cv2.MORPH_CROSS,
    ])
    def test_closing_all_shapes(self, processor, binary_mask, shape):
        result = processor.closing(binary_mask, kernel_shape=shape)
        assert result.shape == binary_mask.shape

    def test_invalid_shape_raises(self, processor, binary_mask):
        with pytest.raises(InvalidKernelError):
            processor.erode(binary_mask, kernel_shape=42)
