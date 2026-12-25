"""
tests.detection.test_detection_visualizer
------------------------------------------
Unit tests for src.detection.detection_visualizer.DetectionVisualizer.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.detection import (
    ContourDetector,
    DetectionConfig,
    DetectionVisualizer,
)
from src.detection.exceptions import DetectionVisualizationError


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

def make_mask(blobs: list, shape=(100, 200)) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for (r0, r1, c0, c1) in blobs:
        mask[r0:r1, c0:c1] = 255
    return mask


@pytest.fixture()
def detector() -> ContourDetector:
    return ContourDetector()


@pytest.fixture()
def visualizer() -> DetectionVisualizer:
    return DetectionVisualizer()


@pytest.fixture()
def color_frame() -> np.ndarray:
    """BGR frame matching the 100x200 masks used below."""
    return np.full((100, 200, 3), 40, dtype=np.uint8)


@pytest.fixture()
def gray_frame() -> np.ndarray:
    return np.full((100, 200), 40, dtype=np.uint8)


@pytest.fixture()
def two_object_mask() -> np.ndarray:
    return make_mask([(20, 50, 30, 120), (60, 90, 10, 40)])


# ---------------------------------------------------------------------------
# Basic drawing
# ---------------------------------------------------------------------------

class TestDraw:
    def test_returns_bgr_image_same_dimensions(
        self, visualizer, detector, color_frame, two_object_mask
    ):
        result = detector.detect(two_object_mask)
        annotated = visualizer.draw(color_frame, result)
        assert annotated.shape == (100, 200, 3)

    def test_original_frame_not_modified(
        self, visualizer, detector, two_object_mask
    ):
        """The visualizer must return a separate image and never
        change the caller's frame."""
        frame = np.full((100, 200, 3), 40, dtype=np.uint8)
        before = frame.copy()
        result = detector.detect(two_object_mask)
        annotated = visualizer.draw(frame, result)
        np.testing.assert_array_equal(frame, before)
        assert annotated is not frame

    def test_grayscale_input_converted_to_bgr(
        self, visualizer, detector, gray_frame, two_object_mask
    ):
        result = detector.detect(two_object_mask)
        annotated = visualizer.draw(gray_frame, result)
        assert annotated.ndim == 3
        assert annotated.shape[2] == 3

    def test_annotated_image_differs_from_plain_copy(
        self, visualizer, detector, two_object_mask
    ):
        """Drawing must actually change pixels relative to the frame."""
        frame = np.full((100, 200, 3), 40, dtype=np.uint8)
        result = detector.detect(two_object_mask)
        annotated = visualizer.draw(frame, result)
        assert not np.array_equal(annotated, np.full_like(frame, 40))

    def test_empty_result_returns_copy(
        self, visualizer, detector, color_frame
    ):
        result = detector.detect(np.zeros((100, 200), dtype=np.uint8))
        annotated = visualizer.draw(color_frame, result)
        assert annotated.shape == color_frame.shape

    def test_dimension_mismatch_raises(
        self, visualizer, detector, two_object_mask
    ):
        result = detector.detect(two_object_mask)
        wrong_frame = np.full((60, 80, 3), 40, dtype=np.uint8)
        with pytest.raises(DetectionVisualizationError):
            visualizer.draw(wrong_frame, result)

    def test_none_frame_raises(self, visualizer, detector, two_object_mask):
        result = detector.detect(two_object_mask)
        with pytest.raises(DetectionVisualizationError):
            visualizer.draw(None, result)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Bounding-box drawing
# ---------------------------------------------------------------------------

class TestBoundingBoxDrawing:
    def test_bbox_region_pixels_changed(
        self, visualizer, detector, two_object_mask
    ):
        """Pixels inside the first object's bounding box must be
        modified by the rectangle / contour drawing."""
        frame = np.full((100, 200, 3), 40, dtype=np.uint8)
        result = detector.detect(two_object_mask)
        obj = result.objects[0]
        annotated = visualizer.draw(frame, result)

        region_before = frame[
            obj.bbox.y: obj.bbox.y2, obj.bbox.x: obj.bbox.x2
        ]
        region_after = annotated[
            obj.bbox.y: obj.bbox.y2, obj.bbox.x: obj.bbox.x2
        ]
        assert not np.array_equal(region_before, region_after)

    def test_bboxes_can_be_disabled(self, visualizer, detector, two_object_mask):
        cfg = DetectionConfig(show_bboxes=False)
        frame = np.full((100, 200, 3), 40, dtype=np.uint8)
        result = detector.detect(two_object_mask)
        with_boxes = visualizer.draw(frame, result)
        without_boxes = visualizer.draw(frame, result, config=cfg)
        assert not np.array_equal(with_boxes, without_boxes)


# ---------------------------------------------------------------------------
# Label drawing
# ---------------------------------------------------------------------------

class TestLabels:
    def test_labels_can_be_disabled(self, visualizer, detector, two_object_mask):
        cfg = DetectionConfig(
            show_object_labels=False,
            show_dimension_labels=False,
            show_count=False,
        )
        frame = np.full((100, 200, 3), 40, dtype=np.uint8)
        result = detector.detect(two_object_mask)
        with_labels = visualizer.draw(frame, result)
        without_labels = visualizer.draw(frame, result, config=cfg)
        assert not np.array_equal(with_labels, without_labels)

    def test_count_can_be_disabled(self, visualizer, detector, two_object_mask):
        cfg = DetectionConfig(show_count=False)
        frame = np.full((100, 200, 3), 40, dtype=np.uint8)
        result = detector.detect(two_object_mask)
        with_count = visualizer.draw(frame, result)
        without_count = visualizer.draw(frame, result, config=cfg)
        assert not np.array_equal(with_count, without_count)

    def test_no_physical_units_in_output(self, visualizer, detector, two_object_mask):
        """Sanity: the default templates must never contain cm/mm —
        pixel dimensions only in this phase."""
        cfg = DetectionConfig()
        assert "cm" not in cfg.dimension_label_template
        assert "mm" not in cfg.dimension_label_template
        assert "px" in cfg.dimension_label_template


# ---------------------------------------------------------------------------
# draw_object
# ---------------------------------------------------------------------------

class TestDrawObject:
    def test_draw_object_modifies_canvas(
        self, visualizer, detector, two_object_mask
    ):
        result = detector.detect(two_object_mask)
        canvas = np.full((100, 200, 3), 40, dtype=np.uint8)
        before = canvas.copy()
        visualizer.draw_object(canvas, result.objects[0])
        assert not np.array_equal(canvas, before)


# ---------------------------------------------------------------------------
# save
# ---------------------------------------------------------------------------

class TestSave:
    def test_save_writes_file(
        self, visualizer, detector, two_object_mask, tmp_path
    ):
        result = detector.detect(two_object_mask)
        frame = np.full((100, 200, 3), 40, dtype=np.uint8)
        annotated = visualizer.draw(frame, result)
        path = visualizer.save(annotated, "annotated_test.png", tmp_path)
        assert path.exists()
        loaded = cv2.imread(str(path))
        assert loaded is not None
        assert loaded.shape == (100, 200, 3)

    def test_save_failure_raises(self, visualizer):
        canvas = np.zeros((10, 10, 3), dtype=np.uint8)
        # Unwritable / non-existent drive directory must raise
        import pathlib
        bad_dir = pathlib.Path("Z:/nonexistent_drive_xyz")
        try:
            visualizer.save(canvas, "x.png", bad_dir)
            raised = False
        except (DetectionVisualizationError, OSError, cv2.error):
            raised = True
        assert raised
