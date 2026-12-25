"""
tests.detection.test_detection_pipeline
----------------------------------------
Integration tests for src.detection.detection_pipeline.DetectionPipeline
(Phases 3-4-5 wiring) and for the mask-based independent runner.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.detection import (
    DetectionPipeline,
    DetectionResult,
)
from src.detection.exceptions import DetectionError, InvalidMaskError
from src.segmentation import SegmentationResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def pipeline() -> DetectionPipeline:
    return DetectionPipeline()


@pytest.fixture()
def synthetic_scene() -> np.ndarray:
    """Dark background with three bright objects (two rectangles and
    a circle) — easy for thresholding."""
    img = np.full((300, 400, 3), 30, dtype=np.uint8)
    cv2.rectangle(img, (60, 60), (240, 150), (190, 190, 200), -1)
    cv2.rectangle(img, (280, 180), (370, 260), (160, 200, 160), -1)
    cv2.circle(img, (320, 80), 35, (200, 180, 150), -1)
    return img


@pytest.fixture()
def two_blobs_mask() -> np.ndarray:
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:50, 30:120] = 255
    mask[60:90, 10:40] = 255
    return mask


# ---------------------------------------------------------------------------
# normalise_mask
# ---------------------------------------------------------------------------

class TestNormaliseMask:
    def test_0_255_mask_unchanged(self, pipeline, two_blobs_mask):
        out = pipeline.normalise_mask(two_blobs_mask)
        np.testing.assert_array_equal(out, two_blobs_mask)

    def test_0_1_mask_upscaled(self, pipeline):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10:20, 10:20] = 1
        out = pipeline.normalise_mask(mask)
        assert out.max() == 255
        assert out[15, 15] == 255

    def test_grayscale_photo_thresholded(self, pipeline):
        grad = np.tile(np.arange(0, 256, dtype=np.uint8), (100, 1))
        out = pipeline.normalise_mask(grad)
        assert set(np.unique(out)) <= {0, 255}

    def test_none_raises(self, pipeline):
        with pytest.raises(InvalidMaskError):
            pipeline.normalise_mask(None)

    def test_float_raises(self, pipeline):
        with pytest.raises(InvalidMaskError):
            pipeline.normalise_mask(np.zeros((10, 10), dtype=np.float32))

    def test_3d_raises(self, pipeline):
        with pytest.raises(InvalidMaskError):
            pipeline.normalise_mask(np.zeros((10, 10, 3), dtype=np.uint8))

    def test_input_not_modified(self, pipeline):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10:20, 10:20] = 1
        before = mask.copy()
        pipeline.normalise_mask(mask)
        np.testing.assert_array_equal(mask, before)


# ---------------------------------------------------------------------------
# process_mask — independent Phase 5 entry point
# ---------------------------------------------------------------------------

class TestProcessMask:
    def test_mask_only_detection(self, pipeline, two_blobs_mask):
        result = pipeline.process_mask(two_blobs_mask)
        assert isinstance(result, DetectionResult)
        assert result.object_count == 2

    def test_0_1_valued_mask_detected(self, pipeline):
        mask = np.zeros((100, 200), dtype=np.uint8)
        mask[20:50, 30:120] = 1
        result = pipeline.process_mask(mask)
        assert result.object_count == 1

    def test_empty_mask_detected_zero(self, pipeline):
        result = pipeline.process_mask(np.zeros((100, 200), dtype=np.uint8))
        assert result.object_count == 0


# ---------------------------------------------------------------------------
# process_frame — full Phase 3-4-5 pipeline
# ---------------------------------------------------------------------------

class TestProcessFrame:
    def test_full_pipeline_detects_objects(self, pipeline, synthetic_scene):
        det_result, seg_result = pipeline.process_frame(synthetic_scene)
        assert isinstance(det_result, DetectionResult)
        assert isinstance(seg_result, SegmentationResult)
        assert det_result.object_count == 3

    def test_pipeline_does_not_mutate_frame(
        self, pipeline, synthetic_scene
    ):
        before = synthetic_scene.copy()
        pipeline.process_frame(synthetic_scene)
        np.testing.assert_array_equal(synthetic_scene, before)

    def test_annotate_returns_new_bgr_image(
        self, pipeline, synthetic_scene
    ):
        det_result, _ = pipeline.process_frame(synthetic_scene)
        annotated = pipeline.annotate(synthetic_scene, det_result)
        assert annotated is not synthetic_scene
        assert annotated.shape == synthetic_scene.shape
        assert not np.array_equal(annotated, synthetic_scene)

    def test_info_reports_frames(self, pipeline, synthetic_scene):
        pipeline.process_frame(synthetic_scene)
        assert pipeline.get_info()["frames_processed"] == 1


# ---------------------------------------------------------------------------
# run_mask — saved-mask runner
# ---------------------------------------------------------------------------

class TestRunMask:
    def test_run_mask_saves_annotated_output(
        self, pipeline, two_blobs_mask, tmp_path
    ):
        mask_path = tmp_path / "mask.png"
        cv2.imwrite(str(mask_path), two_blobs_mask)
        result = pipeline.run_mask(
            str(mask_path), show=False, save=True
        )
        assert result.object_count == 2
        # default save dir is results/images
        from config.settings import settings
        saved = settings.RESULTS_IMAGES_DIR / "detection_mask_mask.png"
        assert saved.exists()

    def test_run_mask_missing_file_raises(self, pipeline):
        with pytest.raises(DetectionError):
            pipeline.run_mask("no_such_mask.png", show=False)


# ---------------------------------------------------------------------------
# run_image — full-pipeline image runner
# ---------------------------------------------------------------------------

class TestRunImage:
    def test_run_image_detects_objects(
        self, pipeline, synthetic_scene, tmp_path
    ):
        image_path = tmp_path / "scene.png"
        cv2.imwrite(str(image_path), synthetic_scene)
        result = pipeline.run_image(str(image_path), show=False, save=False)
        assert result.object_count == 3

    def test_run_image_missing_file_raises(self, pipeline):
        with pytest.raises(DetectionError):
            pipeline.run_image("no_such_image.png", show=False, save=False)
