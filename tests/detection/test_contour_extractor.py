"""
tests.detection.test_contour_extractor
---------------------------------------
Unit tests for src.detection.contour_extractor.ContourExtractor.

All tests use synthetic binary masks — no physical camera required.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.detection.contour_extractor import (
    ContourExtractor,
    validate_binary_mask,
)
from src.detection.detection_config import DetectionConfig
from src.detection.exceptions import (
    ContourExtractionError,
    InvalidMaskError,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def extractor() -> ContourExtractor:
    return ContourExtractor()


@pytest.fixture()
def single_rectangle_mask() -> np.ndarray:
    """100x200 mask with one 90x30 filled rectangle at (30, 20)."""
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:50, 30:120] = 255
    return mask


@pytest.fixture()
def multi_object_mask() -> np.ndarray:
    """100x200 mask with three non-overlapping rectangles."""
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:50, 30:120] = 255    # wide object
    mask[60:90, 10:40] = 255     # square object
    mask[55:75, 60:110] = 255   # flat object
    return mask


@pytest.fixture()
def empty_mask() -> np.ndarray:
    """100x200 all-background mask."""
    return np.zeros((100, 200), dtype=np.uint8)


@pytest.fixture()
def noise_mask() -> np.ndarray:
    """100x200 mask with several 1-3 pixel specks."""
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[10:13, 10:12] = 255
    mask[40, 150] = 255
    mask[70:73, 80:81] = 255
    return mask


# ---------------------------------------------------------------------------
# validate_binary_mask
# ---------------------------------------------------------------------------

class TestValidateBinaryMask:
    def test_valid_mask_passes(self, single_rectangle_mask):
        validate_binary_mask(single_rectangle_mask)  # no exception

    def test_none_raises(self):
        with pytest.raises(InvalidMaskError):
            validate_binary_mask(None)

    def test_non_ndarray_raises(self):
        with pytest.raises(InvalidMaskError):
            validate_binary_mask([[0, 255]])  # type: ignore[arg-type]

    def test_empty_array_raises(self):
        with pytest.raises(InvalidMaskError):
            validate_binary_mask(np.empty((0, 0), dtype=np.uint8))

    def test_3d_raises(self):
        with pytest.raises(InvalidMaskError):
            validate_binary_mask(np.zeros((10, 10, 3), dtype=np.uint8))

    def test_float_dtype_raises(self):
        with pytest.raises(InvalidMaskError):
            validate_binary_mask(
                np.zeros((10, 10), dtype=np.float32)
            )

    def test_int32_dtype_raises(self):
        with pytest.raises(InvalidMaskError):
            validate_binary_mask(np.zeros((10, 10), dtype=np.int32))


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------

class TestExtract:
    def test_single_rectangle_yields_one_contour(
        self, extractor, single_rectangle_mask
    ):
        contours = extractor.extract(single_rectangle_mask)
        assert len(contours) == 1

    def test_multiple_objects_yield_multiple_contours(
        self, extractor, multi_object_mask
    ):
        contours = extractor.extract(multi_object_mask)
        assert len(contours) == 3

    def test_contour_points_recover_rectangle(
        self, extractor, single_rectangle_mask
    ):
        """The bounding rect of the extracted contour must equal the
        drawn rectangle (OpenCV convention: rectangle spans columns
        30..119 and rows 20..49)."""
        contours = extractor.extract(single_rectangle_mask)
        x, y, w, h = cv2.boundingRect(contours[0])
        assert (x, y) == (30, 20)
        assert (w, h) == (90, 30)

    def test_empty_mask_returns_empty_list(self, extractor, empty_mask):
        contours = extractor.extract(empty_mask)
        assert contours == []

    def test_noise_mask_yields_speck_contours(
        self, extractor, noise_mask
    ):
        contours = extractor.extract(noise_mask)
        assert len(contours) == 3

    def test_input_mask_not_modified(self, extractor):
        mask = np.zeros((100, 200), dtype=np.uint8)
        mask[20:50, 30:120] = 255
        before = mask.copy()
        extractor.extract(mask)
        np.testing.assert_array_equal(mask, before)

    def test_retrieval_mode_retr_list_includes_holes(self):
        """RETR_LIST must also return the inner (hole) contour when a
        rectangle has a hole — used to prove the mode is configurable."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[10:90, 10:90] = 255
        mask[40:60, 40:60] = 0   # hole
        cfg = DetectionConfig(retrieval_mode=cv2.RETR_LIST)
        extractor = ContourExtractor(cfg)
        contours, hierarchy = extractor.extract_with_hierarchy(mask)
        assert len(contours) >= 2

    def test_non_zero_binary_values_are_foreground(self, extractor):
        """OpenCV treats any non-zero pixel as foreground, so a mask
        using 1 instead of 255 still yields the same contour."""
        mask = np.zeros((100, 200), dtype=np.uint8)
        mask[20:50, 30:120] = 1
        contours = extractor.extract(mask)
        assert len(contours) == 1
        x, y, w, h = cv2.boundingRect(contours[0])
        assert (w, h) == (90, 30)

    def test_invalid_mask_raises_invalid_mask_error(self, extractor):
        with pytest.raises(InvalidMaskError):
            extractor.extract(None)
        with pytest.raises(InvalidMaskError):
            extractor.extract("not a mask")  # type: ignore[arg-type]

    def test_float_mask_raises(self, extractor):
        with pytest.raises(InvalidMaskError):
            extractor.extract(np.zeros((50, 50), dtype=np.float32))

    def test_invalid_dimensions_raise(self, extractor):
        with pytest.raises(InvalidMaskError):
            extractor.extract(np.zeros((10, 10, 3), dtype=np.uint8))


# ---------------------------------------------------------------------------
# extract_with_hierarchy
# ---------------------------------------------------------------------------

class TestExtractWithHierarchy:
    def test_hierarchy_none_for_empty_mask(self, extractor, empty_mask):
        contours, hierarchy = extractor.extract_with_hierarchy(empty_mask)
        assert contours == []
        assert hierarchy is None

    def test_hierarchy_present_for_objects(
        self, extractor, single_rectangle_mask
    ):
        contours, hierarchy = extractor.extract_with_hierarchy(
            single_rectangle_mask
        )
        assert len(contours) == 1
        assert hierarchy is not None


# ---------------------------------------------------------------------------
# Diagnostics and helpers
# ---------------------------------------------------------------------------

class TestDiagnostics:
    def test_get_info_reports_processed_count(self, extractor, empty_mask):
        assert extractor.get_info()["masks_processed"] == 0
        extractor.extract(empty_mask)
        extractor.extract(empty_mask)
        assert extractor.get_info()["masks_processed"] == 2

    def test_update_config_changes_retrieval_mode(self, extractor):
        cfg = DetectionConfig(retrieval_mode=cv2.RETR_LIST)
        extractor.update_config(cfg)
        assert extractor.config.retrieval_mode == cv2.RETR_LIST

    def test_unpack_result_rejects_garbage(self):
        with pytest.raises(ContourExtractionError):
            ContourExtractor._unpack_result(("bogus",))
