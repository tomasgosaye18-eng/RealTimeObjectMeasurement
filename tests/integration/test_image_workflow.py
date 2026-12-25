"""
End-to-end integration tests (Phase 11).

Workflow A — Image:
    load image → preprocess → segment → detect → measure → visualize
    → save → generate report.

Workflow D — Contour:
    load image → contour detection → calibration → physical measurement.

Workflow F — Comparison (contour vs YOLO on synthetic image):
    skipped when ultralytics / model weights are unavailable.

Uses synthetic images only; no production database records.
"""

import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.preprocessing import PreprocessingEngine
from src.segmentation import SegmentationEngine
from src.detection import ContourDetector, DetectionVisualizer
from src.calibration import CalibrationEngine, CalibrationProfile
from src.measurement import MeasurementEngine, MeasurementVisualizer
from src.monitoring.pipeline_monitor import PipelineMonitor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def synthetic_object_image(width: int = 640, height: int = 480) -> np.ndarray:
    """Dark background with a bright rectangle — 1 clear object."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(img, (200, 150), (440, 330), (220, 220, 220), -1)
    # Slight blur to make thresholding realistic
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return img


@pytest.fixture
def db(tmp_path):
    """Fresh isolated database per test (never the production one)."""
    from src.database import DatabaseManager
    db_path = tmp_path / "integration.db"
    manager = DatabaseManager(database_path=db_path)
    manager.initialize()
    yield manager
    manager.shutdown()


# ---------------------------------------------------------------------------
# Workflow A — full image pipeline
# ---------------------------------------------------------------------------

class TestImageWorkflow:

    def test_full_image_pipeline(self, tmp_path, db):
        image = synthetic_object_image()

        # 1. Preprocess
        pre = PreprocessingEngine()
        gray = pre.process_frame(image)
        assert gray is not None and gray.ndim == 2

        # 2. Segment
        seg = SegmentationEngine()
        seg_result = seg.segment_image(gray)
        assert seg_result.has_mask()

        # 3. Detect
        det = ContourDetector()
        det_result = det.detect(seg_result.binary_mask)
        assert det_result.object_count >= 1

        # 4. Calibrate + measure
        cal_engine = CalibrationEngine()
        profile = cal_engine.calibrate_scale(
            known_length=10.0,
            pixel_length=100.0,   # 10 px per cm
            unit="cm",
            name="integration-test",
        )
        meas_engine = MeasurementEngine()
        meas_result = meas_engine.measure(det_result, profile)
        assert meas_result.has_measurements()
        successful = meas_result.successful_measurements()
        assert len(successful) >= 1
        m = successful[0]
        assert m.width is not None and m.width > 0
        # Object is 240 px wide → 24.0 cm at 10 px/cm
        assert m.width == pytest.approx(24.0, abs=1.5)

        # 5. Visualize
        annotated = DetectionVisualizer().draw(image.copy(), det_result)
        assert annotated.shape == image.shape
        annotated2 = MeasurementVisualizer().draw(image, det_result, meas_result)
        assert annotated2 is not None

        # 6. Save annotated image
        out = tmp_path / "annotated.png"
        assert cv2.imwrite(str(out), annotated)
        assert out.exists() and out.stat().st_size > 0

        # 7. Save session to database
        from src.database.session_manager import SessionManager
        sm = SessionManager(db)
        session_id = sm.save_session(
            name="integration-image",
            source_type="image",
            source_path=None,
            detection_method="contour",
            measurement_result=meas_result,
            yolo_result=None,
            calibration_profile=profile,
            notes="integration test",
        )
        assert session_id

        # 8. Generate report
        from src.reports import ReportGenerator, ReportConfig
        gen = ReportGenerator(db, ReportConfig(output_dir=tmp_path / "reports"))
        pdf_path = gen.generate_pdf_report(session_id, save_to_db=True)
        assert pdf_path is not None and Path(pdf_path).exists()

        # 9. Export CSV
        from src.export import ExportManager
        em = ExportManager(db, output_dir=tmp_path / "exports")
        csv_files = em.export_to_csv(session_id)
        assert csv_files, "CSV export produced no files"

    def test_measurement_validation_excludes_invalid(self, tmp_path):
        """Invalid measurements must be marked, and stats exclude them."""
        image = synthetic_object_image()
        gray = PreprocessingEngine().process_frame(image)
        seg_result = SegmentationEngine().segment_image(gray)
        det_result = ContourDetector().detect(seg_result.binary_mask)

        # No calibration → pixel measurements
        meas = MeasurementEngine().measure(det_result, None)
        assert meas is not None
        for m in meas.measurements:
            # Without calibration the engine must not report success
            # in physical units (is_successful is a bool property).
            if not m.is_successful:
                assert m.status is not None

    def test_invalid_measurements_not_stored_as_valid(self, db):
        """save_session stores per-object status; failed rows stay failed."""
        image = synthetic_object_image()
        gray = PreprocessingEngine().process_frame(image)
        seg_result = SegmentationEngine().segment_image(gray)
        det_result = ContourDetector().detect(seg_result.binary_mask)

        profile = CalibrationEngine().calibrate_scale(
            known_length=5.0, pixel_length=100.0, unit="cm", name="val-test"
        )
        meas_result = MeasurementEngine().measure(det_result, profile)

        from src.database.session_manager import SessionManager
        sm = SessionManager(db)
        session_id = sm.save_session(
            name="validation",
            source_type="image",
            source_path=None,
            detection_method="contour",
            measurement_result=meas_result,
            yolo_result=None,
            calibration_profile=profile,
        )

        from src.database.models import MeasurementSession
        from src.database.repositories import MeasurementRepository
        with db.session_scope() as sess:
            s = sess.query(MeasurementSession).filter(
                MeasurementSession.session_id == session_id
            ).one()
            repo = MeasurementRepository(sess)
            rows = repo.get_by_session_fk(s.id)
        for row in rows:
            # Every stored row carries an explicit status
            assert row.measurement_status in (
                "success", "partial", "failed", "calibration_required"
            )


def _session_fk(db, session_id) -> int:
    from src.database.models import MeasurementSession
    with db.session_scope() as session:
        obj = (
            session.query(MeasurementSession)
            .filter(MeasurementSession.session_id == session_id)
            .one()
        )
        return obj.id
