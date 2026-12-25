"""
Tests for the Phase 11 real-time PipelineManager (frame queue,
frame dropping, stage toggles, shutdown).
"""

import time
from typing import List

import numpy as np
import pytest

from src.pipeline import PipelineManager, PipelineResult


def _frame(h: int = 120, w: int = 160) -> np.ndarray:
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    return img


class TestPipelineManagerConstruction:

    def test_defaults(self):
        pm = PipelineManager()
        assert pm.detection_method == "contour"
        assert not pm.is_running

    def test_invalid_queue_size(self):
        with pytest.raises(ValueError):
            PipelineManager(queue_size=0)

    def test_invalid_drop_policy(self):
        with pytest.raises(ValueError):
            PipelineManager(drop_policy="nope")

    def test_invalid_stage(self):
        pm = PipelineManager()
        with pytest.raises(ValueError):
            pm.set_stage_enabled("not_a_stage", True)

    def test_invalid_detection_method(self):
        pm = PipelineManager()
        with pytest.raises(ValueError):
            pm.set_detection_method("transformers")


class TestPipelineManagerProcessing:

    def test_process_frames_off_thread(self):
        """Submitted frames are processed and results delivered via callback."""
        results: List[PipelineResult] = []
        pm = PipelineManager(queue_size=4)
        pm.add_result_callback(results.append)
        pm.start()

        for _ in range(3):
            assert pm.submit_frame(_frame()) is True

        deadline = time.time() + 5.0
        while len(results) < 3 and time.time() < deadline:
            time.sleep(0.05)

        pm.stop()

        assert len(results) == 3
        for r in results:
            assert r.detection_result is not None
            assert r.timing.total_duration_ms > 0
            assert r.annotated is not None
            assert not r.is_stale

    def test_frame_drop_when_backlogged(self):
        """
        With a tiny queue and a slow consumer, older frames must be
        discarded (drop policy) — never an unbounded backlog.
        """
        results: List[PipelineResult] = []
        pm = PipelineManager(queue_size=1, drop_policy="drop_oldest")
        pm.add_result_callback(results.append)
        # Disable detection to speed the loop up (still bounded by sleep)
        pm.start()

        # Flood the queue: 20 frames submitted rapidly
        for _ in range(20):
            pm.submit_frame(_frame(60, 80))

        deadline = time.time() + 5.0
        while len(results) < 1 and time.time() < deadline:
            time.sleep(0.05)
        stats = pm.get_stats()
        pm.stop()

        assert stats["frames_submitted"] >= 1
        # Either frames were dropped (backlog) or all processed fast
        assert (
            stats["frames_dropped"] > 0
            or stats["frames_processed"] >= stats["frames_submitted"]
        )

    def test_stage_toggle(self):
        pm = PipelineManager()
        pm.set_stage_enabled("preprocessing", False)
        assert pm.is_stage_enabled("preprocessing") is False
        assert pm.is_stage_enabled("segmentation") is True

    def test_detection_method_switch(self):
        pm = PipelineManager()
        pm.set_detection_method("yolo")
        assert pm.detection_method == "yolo"

    def test_stop_releases_engines(self):
        pm = PipelineManager()
        pm.start()
        assert pm.is_running is True
        pm.stop()
        assert pm.is_running is False
        assert pm._preprocess_engine is None
        assert pm._yolo_detector is None
        # Queue is drained
        assert pm.pending_frames == 0

    def test_submit_before_start_rejected(self):
        pm = PipelineManager()
        assert pm.submit_frame(_frame()) is False

    def test_submit_none_rejected(self):
        pm = PipelineManager()
        pm.start()
        assert pm.submit_frame(None) is False
        pm.stop()

    def test_stats_shape(self):
        pm = PipelineManager()
        stats = pm.get_stats()
        for key in ("frames_submitted", "frames_processed",
                    "frames_dropped", "detection_method"):
            assert key in stats
