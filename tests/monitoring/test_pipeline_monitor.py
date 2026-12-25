"""
Tests for the Phase 11 PipelineMonitor.
"""

import numpy as np
import pytest

from src.monitoring.pipeline_monitor import PipelineMonitor


def _gray_frame(h: int = 240, w: int = 320) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = 128
    return img


class TestPipelineMonitor:

    def test_preprocessing_stage(self):
        pm = PipelineMonitor()
        frame = _gray_frame()
        rec, gray = pm.run_preprocessing(frame)
        assert rec.success is True
        assert gray is not None
        assert gray.ndim == 2  # output is grayscale
        assert rec.duration_ms >= 0

    def test_segmentation_stage(self):
        pm = PipelineMonitor()
        frame = _gray_frame()
        _, gray = pm.run_preprocessing(frame)
        rec, seg = pm.run_segmentation(gray)
        assert rec.success is True
        assert seg is not None
        assert hasattr(seg, "binary_mask")

    def test_contour_detection_stage(self):
        pm = PipelineMonitor()
        frame = _gray_frame()
        _, gray = pm.run_preprocessing(frame)
        _, seg = pm.run_segmentation(gray)
        rec, det = pm.run_contour_detection(seg.binary_mask)
        assert rec.success is True
        assert det is not None
        assert hasattr(det, "object_count")

    def test_full_pipeline_no_calibration(self):
        pm = PipelineMonitor()
        frame = _gray_frame()
        timing, results = pm.run_full_pipeline(frame, detection_method="contour")
        assert timing.total_duration_ms > 0
        assert "preprocessed" in results
        assert "seg_result" in results
        assert "detection_result" in results
        assert len(timing.stages) >= 3

    def test_stage_timing_on_failure(self):
        pm = PipelineMonitor()
        # Pass a corrupt binary mask (None) to contour detection
        rec, result = pm.run_contour_detection(np.array([]))
        # Failure recorded without raising to caller
        assert rec.success is False or result is None

    def test_pipeline_frame_counter_increments(self):
        pm = PipelineMonitor()
        frame = _gray_frame()
        t1, _ = pm.run_full_pipeline(frame)
        t2, _ = pm.run_full_pipeline(frame)
        assert t2.frame_id == t1.frame_id + 1
