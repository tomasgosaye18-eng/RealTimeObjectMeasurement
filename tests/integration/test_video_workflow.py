"""
Integration tests (Phase 11) — Workflow B: video; Workflow E: YOLO;
Workflow F: comparison.  Video is synthetic (written to a temp file);
YOLO tests are skipped when ultralytics or model weights are absent.
"""

import time
from pathlib import Path
from typing import List

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.pipeline import PipelineManager, PipelineResult
from src.monitoring.pipeline_monitor import PipelineMonitor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _frame_with_object(h: int = 240, w: int = 320, offset: int = 0) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    x0 = 60 + offset
    cv2.rectangle(img, (x0, 60), (x0 + 100, 160), (220, 220, 220), -1)
    return img


@pytest.fixture
def synthetic_video(tmp_path) -> Path:
    """Create a 20-frame synthetic AVI with one moving bright rectangle."""
    path = tmp_path / "synthetic.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10, (320, 240))
    assert writer.isOpened()
    try:
        for i in range(20):
            writer.write(_frame_with_object(offset=i * 3))
    finally:
        writer.release()
    return path


# ---------------------------------------------------------------------------
# Workflow B — video processing (via pipeline manager)
# ---------------------------------------------------------------------------

class TestVideoWorkflow:

    def test_process_video_frames_through_pipeline(self, synthetic_video):
        cap = cv2.VideoCapture(str(synthetic_video))
        assert cap.isOpened()

        results: List[PipelineResult] = []
        # Queue large enough to hold every frame: the drop policy is
        # exercised separately; here we verify the full 20 frames flow.
        pm = PipelineManager(queue_size=30, drop_policy="drop_oldest")
        pm.add_result_callback(results.append)
        pm.start()

        try:
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                pm.submit_frame(frame)
                frame_idx += 1

            deadline = time.time() + 60.0
            while len(results) < frame_idx and time.time() < deadline:
                time.sleep(0.05)
        finally:
            cap.release()
            stats = pm.get_stats()
            pm.stop()

        assert frame_idx == 20
        assert len(results) == frame_idx, (
            f"processed {len(results)}/{frame_idx}, dropped={stats['frames_dropped']}"
        )
        # Objects detected in synthetic frames
        assert any(r.timing.object_count >= 1 for r in results)
        # Frame ids strictly increasing (no stale ordering)
        ids = [r.frame_id for r in results]
        assert ids == sorted(ids)

    def test_video_reader_source(self, synthetic_video):
        """Phase 2 VideoSource can decode the synthetic file."""
        from src.camera import VideoSource
        src = VideoSource()
        src.open_video(str(synthetic_video))
        count = 0
        while True:
            frame = src.read_frame()
            if frame is None:
                break
            count += 1
        src.release()
        assert count == 20

    def test_yolo_weights_availability_marker(self):
        """
        Records whether YOLO is actually available in this environment.
        Never fabricates: the YOLO workflow below is skipped when the
        weights or package are missing.
        """
        try:
            import ultralytics  # noqa: F401
            from config.settings import settings
            has_weights = Path(settings.YOLO_MODEL_PATH).exists()
        except ImportError:
            has_weights = False
        if not has_weights:
            pytest.skip("ultralytics or YOLO weights not available")


# ---------------------------------------------------------------------------
# Workflow E / F — YOLO + comparison (conditional)
# ---------------------------------------------------------------------------

def _yolo_available() -> bool:
    try:
        import ultralytics  # noqa: F401
        from config.settings import settings
        return Path(settings.YOLO_MODEL_PATH).exists()
    except Exception:
        return False


@pytest.mark.skipif(not _yolo_available(), reason="YOLO weights/ultralytics unavailable")
class TestYoloWorkflow:

    def test_yolo_inference_on_synthetic_image(self):
        from src.yolo import YOLODetector
        from config.settings import settings

        det = YOLODetector()
        det.initialize()
        result = det.detect(_frame_with_object())
        assert result is not None
        assert result.inference_time_ms > 0
        det.release()

    def test_comparison_workflow(self):
        from src.yolo import YOLODetector, DetectionComparator
        from src.preprocessing import PreprocessingEngine
        from src.segmentation import SegmentationEngine
        from src.detection import ContourDetector

        frame = _frame_with_object()

        # Contour pipeline
        gray = PreprocessingEngine().process_frame(frame)
        seg_result = SegmentationEngine().segment_image(gray)
        contour_result = ContourDetector().detect(seg_result.binary_mask)

        # YOLO pipeline
        yolo = YOLODetector()
        yolo.initialize()
        yolo_result = yolo.detect(frame)

        # Comparison
        comparator = DetectionComparator()
        summary = comparator.compare(yolo_result, contour_result)
        assert "yolo_count" in summary and "contour_count" in summary
        # Confidence values are not equivalent between methods
        assert yolo_result.has_detections() or contour_result.has_objects()
        yolo.release()
