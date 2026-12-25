"""
tests.detection.test_contour_filter
-----------------------------------
Unit tests for src.detection.contour_filter.ContourFilter.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.detection.contour_extractor import ContourExtractor
from src.detection.contour_filter import ContourFilter
from src.detection.detection_config import DetectionConfig
from src.detection.exceptions import ContourFilterError


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _mask_with_blobs(blobs: list) -> np.ndarray:
    """Build a 100x200 binary mask with filled rectangles given as
    ``(row_start, row_end, col_start, col_end)``."""
    mask = np.zeros((100, 200), dtype=np.uint8)
    for (r0, r1, c0, c1) in blobs:
        mask[r0:r1, c0:c1] = 255
    return mask


@pytest.fixture()
def extractor() -> ContourExtractor:
    return ContourExtractor()


@pytest.fixture()
def filter_default() -> ContourFilter:
    return ContourFilter()


@pytest.fixture()
def mixed_blobs_mask() -> np.ndarray:
    """One large object, one medium object, one noise speck."""
    return _mask_with_blobs(
        [(20, 60, 20, 170), (70, 85, 10, 45), (5, 7, 150, 152)]
    )


# ---------------------------------------------------------------------------
# Area filtering
# ---------------------------------------------------------------------------

class TestAreaFiltering:
    def test_small_noise_removed_by_default(self, extractor):
        mask = _mask_with_blobs(
            [(20, 50, 30, 120), (5, 7, 150, 152)]   # big + speck
        )
        contours = extractor.extract(mask)
        accepted, rejected = ContourFilter().filter(contours)
        assert len(accepted) == 1
        assert len(rejected) == 1
        x, y, w, h = cv2.boundingRect(accepted[0])
        assert (w, h) == (90, 30)

    def test_min_area_configurable(self, extractor):
        mask = _mask_with_blobs([(50, 60, 30, 80)])   # 30x10 = 300 px
        contours = extractor.extract(mask)

        # Min area above the blob size → rejected
        strict = ContourFilter(DetectionConfig(min_contour_area=500.0))
        accepted, _ = strict.filter(contours)
        assert accepted == []

        # Min area below the blob size → accepted
        loose = ContourFilter(DetectionConfig(min_contour_area=100.0))
        accepted, _ = loose.filter(contours)
        assert len(accepted) == 1

    def test_max_area_filters_huge_blob(self, extractor):
        mask = _mask_with_blobs([(0, 100, 0, 200)])   # whole frame
        contours = extractor.extract(mask)
        cfg = DetectionConfig(max_contour_area=10000.0)
        accepted, rejected = ContourFilter(cfg).filter(contours)
        assert accepted == []
        assert len(rejected) == 1

    def test_empty_contour_list_returns_empty(self, filter_default):
        accepted, rejected = filter_default.filter([])
        assert accepted == []
        assert rejected == []

    def test_none_contour_list_returns_empty(self, filter_default):
        accepted, rejected = filter_default.filter(None)
        assert accepted == []
        assert rejected == []


# ---------------------------------------------------------------------------
# Dimension filtering
# ---------------------------------------------------------------------------

class TestDimensionFiltering:
    def test_min_width_filters_thin_blobs(self, extractor):
        mask = _mask_with_blobs(
            [(20, 50, 30, 34), (20, 50, 60, 160)]   # w=4 (thin) and w=100
        )
        contours = extractor.extract(mask)
        cfg = DetectionConfig(min_bbox_width=5)
        accepted, _ = ContourFilter(cfg).filter(contours)
        assert len(accepted) == 1
        _, _, w, _ = cv2.boundingRect(accepted[0])
        assert w == 100

    def test_min_height_filters_flat_blobs(self, extractor):
        mask = _mask_with_blobs(
            [(20, 23, 30, 90), (40, 70, 30, 90)]   # h=3 and h=30
        )
        contours = extractor.extract(mask)
        cfg = DetectionConfig(min_bbox_height=5)
        accepted, _ = ContourFilter(cfg).filter(contours)
        assert len(accepted) == 1

    def test_max_width_filters_full_frame_blobs(self, extractor):
        mask = _mask_with_blobs([(0, 100, 0, 200)])
        contours = extractor.extract(mask)
        cfg = DetectionConfig(max_bbox_width=150)
        accepted, _ = ContourFilter(cfg).filter(contours)
        assert accepted == []

    def test_max_height_filters_tall_blobs(self, extractor):
        mask = _mask_with_blobs([(0, 100, 40, 80)])
        contours = extractor.extract(mask)
        cfg = DetectionConfig(max_bbox_height=50)
        accepted, _ = ContourFilter(cfg).filter(contours)
        assert accepted == []


# ---------------------------------------------------------------------------
# Aspect-ratio filtering
# ---------------------------------------------------------------------------

class TestAspectRatioFiltering:
    def test_extreme_aspect_blob_rejected(self, extractor):
        mask = _mask_with_blobs([(50, 55, 30, 180)])   # 150x5 → ratio 30
        contours = extractor.extract(mask)
        cfg = DetectionConfig(max_aspect_ratio=20.0)
        accepted, rejected = ContourFilter(cfg).filter(contours)
        assert accepted == []
        assert len(rejected) == 1

    def test_normal_aspect_blob_accepted(self, extractor):
        mask = _mask_with_blobs([(20, 60, 40, 90)])   # 50x40 → 1.25
        contours = extractor.extract(mask)
        accepted, _ = ContourFilter().filter(contours)
        assert len(accepted) == 1

    def test_square_blob_accepted(self, extractor):
        mask = _mask_with_blobs([(20, 50, 30, 60)])
        contours = extractor.extract(mask)
        accepted, _ = ContourFilter().filter(contours)
        assert len(accepted) == 1


# ---------------------------------------------------------------------------
# Combined and structural behaviour
# ---------------------------------------------------------------------------

class TestCombinedBehaviour:
    def test_mixed_scene_keeps_real_objects(self, extractor):
        mask = _mask_with_blobs(
            [
                (20, 60, 20, 170),    # 150x40 large object
                (70, 85, 10, 45),     # 35x15 medium object
                (5, 7, 150, 152),     # 2x2 noise speck
                (92, 93, 5, 155),     # 150x1 extreme-aspect line
            ]
        )
        contours = extractor.extract(mask)
        accepted, rejected = ContourFilter().filter(contours)
        assert len(accepted) == 2
        assert len(rejected) == 2

    def test_is_accepted_single_contour(self, extractor):
        mask = _mask_with_blobs([(20, 50, 30, 120)])
        contours = extractor.extract(mask)
        assert ContourFilter().is_accepted(contours[0]) is True

    def test_rejection_reasons_reported(self, extractor):
        mask = _mask_with_blobs([(5, 7, 150, 152)])
        contours = extractor.extract(mask)
        flt = ContourFilter()
        flt.filter(contours)
        reasons = flt.last_rejection_reasons
        assert "min_area" in reasons

    def test_input_order_preserved_in_accepted(self, extractor):
        """Accepted contours must appear in the same relative order as
        they occur in the input list (OpenCV scans bottom-up, so the
        absolute order is whatever findContours returned)."""
        mask = _mask_with_blobs(
            [(20, 50, 10, 60), (60, 90, 10, 60), (95, 98, 5, 7)]
        )
        contours = extractor.extract(mask)
        accepted, _ = ContourFilter().filter(contours)

        input_ids = [id(c) for c in contours]
        accepted_positions = [
            input_ids.index(id(c)) for c in accepted
        ]
        assert accepted_positions == sorted(accepted_positions)

    def test_malformed_contour_raises(self, filter_default):
        with pytest.raises(ContourFilterError):
            filter_default.filter([[1, 2]])  # type: ignore[list-item]

    def test_empty_contour_rejected_not_raised(self, filter_default):
        empty = np.empty((0, 1, 2), dtype=np.int32)
        accepted, rejected = filter_default.filter([empty])
        assert accepted == []
        assert len(rejected) == 1
