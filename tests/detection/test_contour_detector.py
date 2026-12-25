"""
tests.detection.test_contour_detector
--------------------------------------
Unit tests for src.detection.contour_detector.ContourDetector,
including Phase 4 integration through
``detect_from_segmentation_result``.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.detection import (
    ContourDetector,
    DetectionConfig,
    DetectionResult,
)
from src.detection.exceptions import InvalidMaskError
from src.segmentation import SegmentationEngine, SegmentationConfig


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

def make_mask(blobs: list, shape=(100, 200)) -> np.ndarray:
    """Binary mask with filled rectangles (r0, r1, c0, c1)."""
    mask = np.zeros(shape, dtype=np.uint8)
    for (r0, r1, c0, c1) in blobs:
        mask[r0:r1, c0:c1] = 255
    return mask


@pytest.fixture()
def detector() -> ContourDetector:
    return ContourDetector()


@pytest.fixture()
def one_rectangle_mask() -> np.ndarray:
    return make_mask([(20, 50, 30, 120)])


@pytest.fixture()
def three_object_mask() -> np.ndarray:
    return make_mask(
        [
            (20, 50, 30, 120),    # 90x30 wide
            (60, 90, 10, 40),     # 30x30 square
            (55, 75, 60, 110),    # 50x20 flat
        ]
    )


@pytest.fixture()
def noisy_mask() -> np.ndarray:
    """Two real objects plus three specks of noise."""
    return make_mask(
        [
            (20, 50, 30, 120),
            (60, 90, 10, 40),
            (5, 7, 150, 152),     # 2x2 speck
            (8, 11, 5, 7),        # 2x3 speck
            (95, 97, 100, 102),   # 2x2 speck
        ]
    )


# ---------------------------------------------------------------------------
# Single-object detection
# ---------------------------------------------------------------------------

class TestSingleObject:
    def test_one_rectangle_detected(self, detector, one_rectangle_mask):
        result = detector.detect(one_rectangle_mask)
        assert result.object_count == 1

    def test_bounding_box_close_to_expected(
        self, detector, one_rectangle_mask
    ):
        """Bounding box must match the drawn rectangle: columns 30..119
        and rows 20..49 → (30, 20, 90, 30)."""
        result = detector.detect(one_rectangle_mask)
        obj = result.objects[0]
        x, y, w, h = obj.bbox.as_tuple()
        assert x == 30 and y == 20
        assert w == 90 and h == 30

    def test_result_is_detection_result(self, detector, one_rectangle_mask):
        result = detector.detect(one_rectangle_mask)
        assert isinstance(result, DetectionResult)

    def test_mask_shape_recorded(self, detector, one_rectangle_mask):
        result = detector.detect(one_rectangle_mask)
        assert result.mask_shape == (100, 200)


# ---------------------------------------------------------------------------
# Multi-object detection
# ---------------------------------------------------------------------------

class TestMultipleObjects:
    def test_three_objects_detected(self, detector, three_object_mask):
        result = detector.detect(three_object_mask)
        assert result.object_count == 3
        assert result.total_contours_accepted == 3

    def test_object_ids_sequential(self, detector, three_object_mask):
        result = detector.detect(three_object_mask)
        ids = [obj.object_id for obj in result.objects]
        assert ids == [0, 1, 2]

    def test_object_ids_restart_each_frame(
        self, detector, three_object_mask
    ):
        """IDs are unique within a frame, not across frames."""
        r1 = detector.detect(three_object_mask)
        r2 = detector.detect(three_object_mask)
        assert [o.object_id for o in r1.objects] == [0, 1, 2]
        assert [o.object_id for o in r2.objects] == [0, 1, 2]

    def test_each_object_has_bounding_box(self, detector, three_object_mask):
        result = detector.detect(three_object_mask)
        for obj in result.objects:
            assert obj.bbox.width >= 1
            assert obj.bbox.height >= 1
            assert obj.bbox.x >= 0
            assert obj.bbox.y >= 0

    def test_all_properties_calculated(self, detector, three_object_mask):
        result = detector.detect(three_object_mask)
        for obj in result.objects:
            assert obj.contour_area > 0
            assert obj.perimeter > 0
            assert obj.aspect_ratio > 0
            assert 0 < obj.solidity <= 1.0
            assert obj.bbox_area > 0

    def test_count_matches_accepted_objects(
        self, detector, three_object_mask
    ):
        result = detector.detect(three_object_mask)
        assert result.object_count == len(result.objects)
        assert result.object_count == result.total_contours_accepted


# ---------------------------------------------------------------------------
# Noise filtering through the engine
# ---------------------------------------------------------------------------

class TestNoiseFiltering:
    def test_noise_removed(self, detector, noisy_mask):
        result = detector.detect(noisy_mask)
        assert result.object_count == 2
        assert result.total_contours_found == 5

    def test_filtering_removes_below_min_area(self, detector):
        """A blob whose area falls below a configured minimum must be
        rejected by the engine."""
        mask = make_mask([(50, 60, 30, 80)])   # 50x10 → contour area ~441
        loose = DetectionConfig(min_contour_area=100.0)
        result = detector.detect(mask, config=loose)
        assert result.object_count == 1

        strict = DetectionConfig(min_contour_area=1000.0)
        result = detector.detect(mask, config=strict)
        assert result.object_count == 0
        assert result.total_contours_found == 1


# ---------------------------------------------------------------------------
# Aspect-ratio variety
# ---------------------------------------------------------------------------

class TestAspectRatioVariety:
    def test_different_aspect_ratios_detected_independently(
        self, detector
    ):
        mask = make_mask(
            [
                (10, 40, 10, 70),    # 60x30 → 2.0
                (50, 90, 10, 40),    # 30x40 → 0.75
                (50, 70, 60, 180),   # 120x20 → 6.0
            ]
        )
        result = detector.detect(mask)
        assert result.object_count == 3
        ratios = sorted(
            round(obj.aspect_ratio, 2) for obj in result.objects
        )
        assert ratios == [0.75, 2.0, 6.0]

    def test_aspect_ratio_filter_excludes_extreme_shapes(self, detector):
        mask = make_mask(
            [(10, 40, 10, 70), (50, 55, 10, 190)]   # normal + 180x5 line
        )
        cfg = DetectionConfig(max_aspect_ratio=10.0)
        result = detector.detect(mask, config=cfg)
        assert result.object_count == 1


# ---------------------------------------------------------------------------
# Empty and invalid inputs
# ---------------------------------------------------------------------------

class TestInvalidInputs:
    def test_empty_mask_zero_objects(self, detector):
        result = detector.detect(np.zeros((100, 200), dtype=np.uint8))
        assert result.object_count == 0
        assert result.status.success is True
        assert result.objects == []

    def test_none_mask_raises(self, detector):
        with pytest.raises(InvalidMaskError):
            detector.detect(None)

    def test_non_ndarray_raises(self, detector):
        with pytest.raises(InvalidMaskError):
            detector.detect("mask")  # type: ignore[arg-type]

    def test_float_mask_raises(self, detector):
        with pytest.raises(InvalidMaskError):
            detector.detect(np.zeros((100, 200), dtype=np.float32))

    def test_3d_mask_raises(self, detector):
        with pytest.raises(InvalidMaskError):
            detector.detect(np.zeros((100, 200, 3), dtype=np.uint8))

    def test_empty_array_raises(self, detector):
        with pytest.raises(InvalidMaskError):
            detector.detect(np.empty((0, 0), dtype=np.uint8))

    def test_all_white_mask_detected_as_one_object(self, detector):
        """An all-foreground mask is a single full-frame object."""
        result = detector.detect(np.full((60, 80), 255, dtype=np.uint8))
        assert result.object_count == 1
        obj = result.objects[0]
        assert obj.bbox.as_tuple() == (0, 0, 80, 60)


# ---------------------------------------------------------------------------
# Large objects
# ---------------------------------------------------------------------------

class TestLargeObject:
    def test_large_object_detected(self, detector):
        mask = make_mask([(5, 95, 5, 195)], shape=(100, 200))
        result = detector.detect(mask)
        assert result.object_count == 1
        obj = result.objects[0]
        assert obj.bbox.as_tuple() == (5, 5, 190, 90)
        assert obj.bbox_area == 190 * 90

    def test_full_frame_object_within_max_area(self, detector):
        mask = np.full((100, 200), 255, dtype=np.uint8)
        result = detector.detect(mask)
        # contour area 199*99 = 19701 < default max 250000 → accepted
        assert result.object_count == 1


# ---------------------------------------------------------------------------
# Structured result and status
# ---------------------------------------------------------------------------

class TestResultStructure:
    def test_status_success_true(self, detector, one_rectangle_mask):
        result = detector.detect(one_rectangle_mask)
        assert result.status.success is True
        assert "1" in result.status.message

    def test_processing_time_positive(self, detector, one_rectangle_mask):
        result = detector.detect(one_rectangle_mask)
        assert result.processing_time_ms >= 0.0

    def test_as_dict_serialisable(self, detector, three_object_mask):
        result = detector.detect(three_object_mask)
        d = result.as_dict()
        assert d["object_count"] == 3
        assert len(d["objects"]) == 3
        assert "contour" not in d["objects"][0]

    def test_get_object_by_id(self, detector, three_object_mask):
        result = detector.detect(three_object_mask)
        obj = result.get_object(1)
        assert obj is not None
        assert obj.object_id == 1
        assert result.get_object(99) is None

    def test_has_objects(self, detector, three_object_mask):
        r1 = detector.detect(three_object_mask)
        r2 = detector.detect(np.zeros((100, 200), dtype=np.uint8))
        assert r1.has_objects() is True
        assert r2.has_objects() is False

    def test_update_config_changes_filtering(self, detector):
        mask = make_mask([(50, 60, 30, 80)])
        detector.update_config(DetectionConfig(min_contour_area=1000.0))
        result = detector.detect(mask)
        assert result.object_count == 0

    def test_detection_info_reports_frames(self, detector, one_rectangle_mask):
        detector.detect(one_rectangle_mask)
        detector.detect(one_rectangle_mask)
        assert detector.get_detection_info()["masks_processed"] == 2

    def test_reset_stats(self, detector, one_rectangle_mask):
        detector.detect(one_rectangle_mask)
        detector.reset_stats()
        assert detector.get_detection_info()["masks_processed"] == 0


# ---------------------------------------------------------------------------
# Phase 4 integration
# ---------------------------------------------------------------------------

class TestPhase4Integration:
    def test_detect_from_segmentation_result(self):
        """Full Phase 4 → Phase 5 flow: build a synthetic frame, segment
        it with the real SegmentationEngine, then detect on the binary
        mask."""
        # Synthetic bright object on dark background — easy case for
        # Otsu/binary thresholding.
        frame = np.zeros((120, 160), dtype=np.uint8)
        frame[30:90, 20:90] = 220    # object 1
        frame[40:80, 110:150] = 200  # object 2

        seg_cfg = SegmentationConfig(enable_adaptive=False)
        seg_result = SegmentationEngine(seg_cfg).segment_image(frame)
        assert seg_result.has_mask()

        detector = ContourDetector()
        result = detector.detect_from_segmentation_result(seg_result)
        assert result.object_count == 2

        boxes = sorted(
            [obj.bbox.as_tuple() for obj in result.objects]
        )
        assert all(w > 0 and h > 0 for (x, y, w, h) in boxes)

    def test_segmentation_result_without_mask_raises(self):
        # A config with every thresholding method disabled produces no
        # binary mask — detect must reject it clearly.
        seg_cfg = SegmentationConfig(
            enable_binary=False,
            enable_adaptive=False,
            enable_otsu=False,
        )
        seg_result = SegmentationEngine(seg_cfg).segment_image(
            np.zeros((60, 80), dtype=np.uint8)
        )
        detector = ContourDetector()
        with pytest.raises(InvalidMaskError):
            detector.detect_from_segmentation_result(seg_result)

    def test_non_segmentation_result_raises(self, detector):
        with pytest.raises(InvalidMaskError):
            detector.detect_from_segmentation_result("not a result")

    def test_input_mask_not_mutated(self, detector, one_rectangle_mask):
        before = one_rectangle_mask.copy()
        detector.detect(one_rectangle_mask)
        np.testing.assert_array_equal(one_rectangle_mask, before)
