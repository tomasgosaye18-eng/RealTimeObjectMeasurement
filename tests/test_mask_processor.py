"""
tests.test_mask_processor
--------------------------
Unit tests for src.segmentation.mask_processor.MaskProcessor.

All tests use synthetic NumPy images — no physical camera is required.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.segmentation.exceptions import InvalidImageError, InvalidMaskError
from src.segmentation.mask_processor import MaskProcessor


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mp() -> MaskProcessor:
    return MaskProcessor()


@pytest.fixture()
def valid_binary_mask() -> np.ndarray:
    """60×80 strict binary mask (values 0 and 255 only)."""
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[20:40, 25:55] = 255
    return mask


@pytest.fixture()
def all_zero_mask() -> np.ndarray:
    """60×80 mask with all pixels at 0 (empty foreground)."""
    return np.zeros((60, 80), dtype=np.uint8)


@pytest.fixture()
def all_white_mask() -> np.ndarray:
    """60×80 mask with all pixels at 255 (full foreground)."""
    return np.full((60, 80), 255, dtype=np.uint8)


@pytest.fixture()
def non_binary_mask() -> np.ndarray:
    """60×80 mask with pixel values {0, 1} — compatible, not strict binary."""
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[20:40, 25:55] = 1   # value 1 instead of 255
    return mask


@pytest.fixture()
def float_mask() -> np.ndarray:
    """60×80 float32 mask in [0, 1] range."""
    mask = np.zeros((60, 80), dtype=np.float32)
    mask[20:40, 25:55] = 1.0
    return mask


@pytest.fixture()
def reference_image() -> np.ndarray:
    """60×80 grayscale uint8 image for dimension checks."""
    return np.zeros((60, 80), dtype=np.uint8)


# ---------------------------------------------------------------------------
# validate_mask
# ---------------------------------------------------------------------------

class TestValidateMask:
    # --- Passing cases ---

    def test_valid_binary_mask_returns_true(self, mp, valid_binary_mask):
        assert mp.validate_mask(valid_binary_mask) is True

    def test_all_zero_mask_is_valid(self, mp, all_zero_mask):
        """All-zero is structurally valid — it just has no foreground."""
        assert mp.validate_mask(all_zero_mask) is True

    def test_all_white_mask_is_valid(self, mp, all_white_mask):
        assert mp.validate_mask(all_white_mask) is True

    def test_valid_with_matching_reference_shape(
        self, mp, valid_binary_mask, reference_image
    ):
        assert mp.validate_mask(
            valid_binary_mask, reference_shape=reference_image.shape
        ) is True

    # --- Failing cases — returns False by default ---

    def test_none_returns_false(self, mp):
        assert mp.validate_mask(None) is False  # type: ignore[arg-type]

    def test_non_ndarray_returns_false(self, mp):
        assert mp.validate_mask([[0, 255], [255, 0]]) is False  # type: ignore[arg-type]

    def test_empty_array_returns_false(self, mp):
        assert mp.validate_mask(np.array([], dtype=np.uint8)) is False

    def test_float_dtype_returns_false(self, mp):
        assert mp.validate_mask(np.zeros((60, 80), dtype=np.float32)) is False

    def test_3d_array_returns_false(self, mp):
        assert mp.validate_mask(
            np.zeros((60, 80, 3), dtype=np.uint8)
        ) is False

    def test_non_binary_values_returns_false(self, mp, non_binary_mask):
        assert mp.validate_mask(non_binary_mask) is False

    def test_values_containing_128_returns_false(self, mp):
        mask = np.zeros((60, 80), dtype=np.uint8)
        mask[30, 30] = 128   # not 0 or 255
        assert mp.validate_mask(mask) is False

    def test_shape_mismatch_returns_false(self, mp, valid_binary_mask):
        assert mp.validate_mask(
            valid_binary_mask, reference_shape=(100, 100)
        ) is False

    # --- raise_on_failure=True mode ---

    def test_raises_on_none_when_flag_set(self, mp):
        with pytest.raises(InvalidMaskError):
            mp.validate_mask(None, raise_on_failure=True)  # type: ignore[arg-type]

    def test_raises_on_non_binary_values_when_flag_set(self, mp, non_binary_mask):
        with pytest.raises(InvalidMaskError):
            mp.validate_mask(non_binary_mask, raise_on_failure=True)

    def test_raises_on_shape_mismatch_when_flag_set(self, mp, valid_binary_mask):
        with pytest.raises(InvalidMaskError):
            mp.validate_mask(
                valid_binary_mask,
                reference_shape=(100, 100),
                raise_on_failure=True,
            )


# ---------------------------------------------------------------------------
# normalize_mask
# ---------------------------------------------------------------------------

class TestNormalizeMask:
    def test_strict_binary_returned_as_copy(self, mp, valid_binary_mask):
        result = mp.normalize_mask(valid_binary_mask)
        assert result.dtype == np.uint8
        unique = set(np.unique(result).tolist())
        assert unique.issubset({0, 255})

    def test_non_binary_uint8_normalized(self, mp, non_binary_mask):
        """Values {0, 1} should be mapped to {0, 255}."""
        result = mp.normalize_mask(non_binary_mask)
        unique = set(np.unique(result).tolist())
        assert unique.issubset({0, 255})
        # Confirm foreground location is now 255
        assert result[25, 30] == 255
        assert result[5,  5]  == 0

    def test_float32_mask_normalized(self, mp, float_mask):
        """float32 mask in [0, 1] should become uint8 binary {0, 255}."""
        result = mp.normalize_mask(float_mask)
        assert result.dtype == np.uint8
        unique = set(np.unique(result).tolist())
        assert unique.issubset({0, 255})

    def test_all_zero_mask_stays_zero(self, mp, all_zero_mask):
        result = mp.normalize_mask(all_zero_mask)
        assert result.max() == 0

    def test_all_white_mask_stays_white(self, mp, all_white_mask):
        result = mp.normalize_mask(all_white_mask)
        assert result.min() == 255

    def test_output_shape_preserved(self, mp, valid_binary_mask):
        result = mp.normalize_mask(valid_binary_mask)
        assert result.shape == valid_binary_mask.shape

    def test_input_not_mutated(self, mp, non_binary_mask):
        copy = non_binary_mask.copy()
        mp.normalize_mask(non_binary_mask)
        np.testing.assert_array_equal(non_binary_mask, copy)

    def test_raises_on_none(self, mp):
        with pytest.raises(InvalidImageError):
            mp.normalize_mask(None)  # type: ignore[arg-type]

    def test_raises_on_empty(self, mp):
        with pytest.raises(InvalidImageError):
            mp.normalize_mask(np.array([], dtype=np.uint8))

    def test_raises_on_3d_input(self, mp):
        with pytest.raises(InvalidImageError):
            mp.normalize_mask(np.zeros((60, 80, 3), dtype=np.uint8))

    def test_raises_on_unsupported_dtype(self, mp):
        with pytest.raises(InvalidMaskError):
            mp.normalize_mask(
                np.zeros((60, 80), dtype=np.int32)  # int32 not supported
            )


# ---------------------------------------------------------------------------
# get_mask_statistics
# ---------------------------------------------------------------------------

class TestGetMaskStatistics:
    def test_returns_dict(self, mp, valid_binary_mask):
        stats = mp.get_mask_statistics(valid_binary_mask)
        assert isinstance(stats, dict)

    def test_required_keys_present(self, mp, valid_binary_mask):
        stats = mp.get_mask_statistics(valid_binary_mask)
        for key in (
            "total_pixels", "foreground_pixels", "background_pixels",
            "foreground_percent", "background_percent",
            "height", "width", "is_empty",
        ):
            assert key in stats, f"Missing key: {key}"

    def test_total_pixels_correct(self, mp, valid_binary_mask):
        stats = mp.get_mask_statistics(valid_binary_mask)
        assert stats["total_pixels"] == 60 * 80

    def test_foreground_pixels_correct(self, mp, valid_binary_mask):
        # Foreground rectangle is 20 rows × 30 cols = 600 pixels
        stats = mp.get_mask_statistics(valid_binary_mask)
        assert stats["foreground_pixels"] == 600

    def test_background_pixels_correct(self, mp, valid_binary_mask):
        stats = mp.get_mask_statistics(valid_binary_mask)
        assert stats["background_pixels"] == (60 * 80) - 600

    def test_foreground_percent_range(self, mp, valid_binary_mask):
        stats = mp.get_mask_statistics(valid_binary_mask)
        assert 0.0 <= stats["foreground_percent"] <= 100.0

    def test_foreground_and_background_percent_sum_to_100(
        self, mp, valid_binary_mask
    ):
        stats = mp.get_mask_statistics(valid_binary_mask)
        total_pct = round(
            stats["foreground_percent"] + stats["background_percent"], 2
        )
        assert total_pct == 100.0

    def test_all_zero_mask_is_empty(self, mp, all_zero_mask):
        stats = mp.get_mask_statistics(all_zero_mask)
        assert stats["is_empty"] is True
        assert stats["foreground_pixels"] == 0
        assert stats["foreground_percent"] == 0.0

    def test_all_white_mask_full_foreground(self, mp, all_white_mask):
        stats = mp.get_mask_statistics(all_white_mask)
        assert stats["is_empty"] is False
        assert stats["foreground_percent"] == 100.0

    def test_height_and_width_correct(self, mp, valid_binary_mask):
        stats = mp.get_mask_statistics(valid_binary_mask)
        assert stats["height"] == 60
        assert stats["width"]  == 80

    def test_raises_on_none(self, mp):
        with pytest.raises(InvalidImageError):
            mp.get_mask_statistics(None)  # type: ignore[arg-type]

    def test_raises_on_3d_input(self, mp):
        with pytest.raises(InvalidImageError):
            mp.get_mask_statistics(np.zeros((60, 80, 3), dtype=np.uint8))

    def test_raises_on_float_dtype(self, mp):
        with pytest.raises(InvalidImageError):
            mp.get_mask_statistics(np.zeros((60, 80), dtype=np.float32))


# ---------------------------------------------------------------------------
# check_dimensions_match
# ---------------------------------------------------------------------------

class TestCheckDimensionsMatch:
    def test_matching_2d_dimensions(self, mp, valid_binary_mask, reference_image):
        assert mp.check_dimensions_match(valid_binary_mask, reference_image) is True

    def test_matching_mask_vs_3channel_reference(self, mp, valid_binary_mask):
        ref_color = np.zeros((60, 80, 3), dtype=np.uint8)
        assert mp.check_dimensions_match(valid_binary_mask, ref_color) is True

    def test_mismatched_dimensions_returns_false(self, mp, valid_binary_mask):
        ref = np.zeros((100, 100), dtype=np.uint8)
        assert mp.check_dimensions_match(valid_binary_mask, ref) is False

    def test_raises_on_none_mask(self, mp, reference_image):
        with pytest.raises(InvalidImageError):
            mp.check_dimensions_match(None, reference_image)  # type: ignore[arg-type]

    def test_raises_on_none_reference(self, mp, valid_binary_mask):
        with pytest.raises(InvalidImageError):
            mp.check_dimensions_match(valid_binary_mask, None)  # type: ignore[arg-type]
