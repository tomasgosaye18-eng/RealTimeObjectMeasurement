"""
object_detection_page.py
========================
Object detection workspace (Phase 5 + Phase 8 integration).
"""

import logging
import time
from pathlib import Path
from typing import Optional, List

import numpy as np
from PySide6.QtCore import Qt, QThread, QObject, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QLabel, QFileDialog, QComboBox,
    QSpinBox, QDoubleSpinBox, QProgressBar, QTextEdit,
)

from ..utils.ui_helpers import UIHelpers
from ..widgets.image_viewer import ImageViewer
from ..widgets.notification_widget import NotificationWidget
from ..workers.detection_worker import DetectionWorker

from src.yolo import YOLODetector, YOLOConfig, YOLOResult
from src.yolo.yolo_visualizer import YOLOVisualizer
from src.detection import DetectionPipeline
from src.detection.detection_result import DetectionResult
from src.camera import ImageSource

logger = logging.getLogger(__name__)

_DATASET_DIR = str(Path("datasets"))


# ---------------------------------------------------------------------------
# Background batch worker
# ---------------------------------------------------------------------------

class BatchWorker(QObject):
    """Runs batch detection on a list of images off the main thread."""

    progress    = Signal(int, int)        # (done, total)
    image_done  = Signal(str, int, bool)  # (filename, detections, success)
    finished    = Signal(int, int, int, float)  # (total, detections, errors, elapsed)

    def __init__(
        self,
        images: List[Path],
        method: str,
        yolo_detector: Optional[YOLODetector] = None,
        contour_pipeline: Optional[DetectionPipeline] = None,
        hybrid_pipeline=None,
    ):
        super().__init__()
        self._images   = images
        self._method   = method
        self._yolo     = yolo_detector
        self._pipeline = contour_pipeline
        self._hybrid   = hybrid_pipeline
        self._stop     = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        total      = len(self._images)
        detections = 0
        errors     = 0
        t0         = time.time()

        for i, img_path in enumerate(self._images):
            if self._stop:
                break
            try:
                src = ImageSource()
                src.load_image(str(img_path))
                img = src.get_image()

                if self._method == "yolo":
                    result = self._yolo.detect(img)
                    n = result.detection_count
                elif self._method == "hybrid":
                    outcome = self._hybrid.process(img)
                    n = outcome.detection_result.detection_count
                else:
                    det_result, _ = self._pipeline.process_frame(img)
                    n = det_result.object_count

                detections += n
                self.image_done.emit(img_path.name, n, True)

            except Exception as exc:
                logger.warning("Batch error %s: %s", img_path.name, exc)
                errors += 1
                self.image_done.emit(img_path.name, 0, False)

            self.progress.emit(i + 1, total)

        self.finished.emit(total, detections, errors, time.time() - t0)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

class ObjectDetectionPage(QWidget):
    """Object detection page with YOLO and contour detection support."""

    def __init__(self, app_controller, parent=None):
        super().__init__(parent)
        self._controller = app_controller

        self._yolo_detector:   Optional[YOLODetector]   = None
        self._contour_pipeline: Optional[DetectionPipeline] = None
        self._hybrid_pipeline = None

        self._worker:        Optional[DetectionWorker] = None
        self._worker_thread: Optional[QThread]         = None
        self._batch_worker:  Optional[BatchWorker]     = None
        self._batch_thread:  Optional[QThread]         = None

        self._current_image: Optional[np.ndarray] = None
        self._current_path:  Optional[Path]        = None

        # live batch stats
        self._batch_total      = 0
        self._batch_detections = 0
        self._batch_errors     = 0

        self._setup_ui()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_control_panel())
        root.addWidget(self._build_right_panel(), 1)

    def _build_control_panel(self) -> QWidget:
        panel = QWidget()
        panel.setFixedWidth(300)
        panel.setObjectName("controlPanel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 16, 12, 16)
        lay.setSpacing(10)

        lay.addWidget(UIHelpers.create_label("Object Detection", "title"))

        # Method
        mb = QGroupBox("Detection Method")
        mbl = QVBoxLayout(mb)
        mbl.setContentsMargins(8, 6, 8, 8)
        self._method_combo = QComboBox()
        self._method_combo.addItems([
            "YOLO  (Deep Learning)",
            "Hybrid  (RF-DETR + Classifier)",
        ])
        mbl.addWidget(self._method_combo)
        lay.addWidget(mb)

        # YOLO params — use compact inline rows (label + spinbox side by side)
        yb = QGroupBox("YOLO Parameters")
        ybl = QVBoxLayout(yb)
        ybl.setContentsMargins(8, 6, 8, 8)
        ybl.setSpacing(6)

        def _param_row(label_text, widget):
            row = QHBoxLayout()
            row.setSpacing(8)
            lbl = QLabel(label_text)
            lbl.setMinimumWidth(130)
            row.addWidget(lbl)
            row.addWidget(widget)
            ybl.addLayout(row)

        self._conf_spin = QDoubleSpinBox()
        self._conf_spin.setRange(0.01, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setValue(0.5)
        self._conf_spin.setFixedWidth(70)
        _param_row("Confidence:", self._conf_spin)

        self._iou_spin = QDoubleSpinBox()
        self._iou_spin.setRange(0.01, 1.0)
        self._iou_spin.setSingleStep(0.05)
        self._iou_spin.setValue(0.45)
        self._iou_spin.setFixedWidth(70)
        _param_row("IoU threshold:", self._iou_spin)

        self._imgsz_spin = QSpinBox()
        self._imgsz_spin.setRange(320, 1280)
        self._imgsz_spin.setSingleStep(32)
        self._imgsz_spin.setValue(640)
        self._imgsz_spin.setFixedWidth(70)
        _param_row("Image size (px):", self._imgsz_spin)

        lay.addWidget(yb)

        # Buttons
        self._open_btn = UIHelpers.create_button("📂  Open Image", "primary")
        self._open_btn.clicked.connect(self._open_image)
        lay.addWidget(self._open_btn)

        self._detect_btn = UIHelpers.create_button("🔍  Run Detection", "primary")
        self._detect_btn.clicked.connect(self._run_detection)
        self._detect_btn.setEnabled(False)
        lay.addWidget(self._detect_btn)

        self._batch_btn = UIHelpers.create_button("📁  Batch Dataset Folder", "secondary")
        self._batch_btn.clicked.connect(self._batch_folder)
        lay.addWidget(self._batch_btn)

        self._all_btn = UIHelpers.create_button("🗂  Run ALL Datasets", "secondary")
        self._all_btn.clicked.connect(self._batch_all)
        lay.addWidget(self._all_btn)

        self._stop_btn = UIHelpers.create_button("⏹  Stop Batch", "secondary")
        self._stop_btn.clicked.connect(self._stop_batch)
        self._stop_btn.setEnabled(False)
        lay.addWidget(self._stop_btn)

        # Progress
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        lay.addWidget(self._progress)

        self._progress_label = QLabel("")
        self._progress_label.setAlignment(Qt.AlignCenter)
        lay.addWidget(self._progress_label)

        lay.addStretch()
        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(20, 20, 20, 20)
        lay.setSpacing(12)

        self._notification = NotificationWidget()
        lay.addWidget(self._notification)

        viewers = QHBoxLayout()
        viewers.setSpacing(12)

        og = QGroupBox("Original Image")
        ogl = QVBoxLayout(og)
        ogl.setContentsMargins(6, 6, 6, 6)
        self._original_viewer = ImageViewer()
        self._original_viewer.setMinimumHeight(350)
        ogl.addWidget(self._original_viewer)
        viewers.addWidget(og)

        rg = QGroupBox("Detection Result")
        rgl = QVBoxLayout(rg)
        rgl.setContentsMargins(6, 6, 6, 6)
        self._result_viewer = ImageViewer()
        self._result_viewer.setMinimumHeight(350)
        rgl.addWidget(self._result_viewer)
        viewers.addWidget(rg)

        lay.addLayout(viewers, 3)

        ig = QGroupBox("Detection Info")
        igl = QVBoxLayout(ig)
        igl.setContentsMargins(6, 6, 6, 6)
        self._info_text = QTextEdit()
        self._info_text.setReadOnly(True)
        self._info_text.setMaximumHeight(130)
        igl.addWidget(self._info_text)
        lay.addWidget(ig, 1)

        return panel

    # ------------------------------------------------------------------
    # Open single image
    # ------------------------------------------------------------------

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", _DATASET_DIR,
            "Images (*.jpg *.jpeg *.png *.bmp *.tiff)"
        )
        if not path:
            return
        try:
            src = ImageSource()
            src.load_image(path)
            self._current_image = src.get_image()
            self._current_path  = Path(path)
            self._original_viewer.display_cv_image(self._current_image)
            self._result_viewer.clear()
            self._info_text.clear()
            self._detect_btn.setEnabled(True)
            self._notification.show_success(f"Loaded: {self._current_path.name}")
        except Exception as exc:
            self._notification.show_error(f"Could not load image: {exc}")

    # ------------------------------------------------------------------
    # Single-image detection
    # ------------------------------------------------------------------

    def _run_detection(self) -> None:
        if self._current_image is None:
            return
        method = "hybrid" if self._method_combo.currentIndex() == 1 else "yolo"
        self._lock_controls(True)
        self._progress.setRange(0, 0)
        self._progress.setVisible(True)
        self._notification.show_info(f"Running {method.upper()} detection…")

        if method == "yolo" and self._yolo_detector is None:
            try:
                self._yolo_detector = self._make_yolo()
            except Exception as exc:
                self._notification.show_error(f"YOLO init failed: {exc}")
                self._lock_controls(False)
                return
        if method == "hybrid" and self._hybrid_pipeline is None:
            try:
                from src.pipeline.detection_classification_pipeline import (
                    DetectionClassificationPipeline,
                )
                self._hybrid_pipeline = DetectionClassificationPipeline()
                self._hybrid_pipeline.detector.initialize()
            except Exception as exc:
                self._notification.show_error(f"Hybrid init failed: {exc}")
                self._lock_controls(False)
                return
        if method == "contour" and self._contour_pipeline is None:
            self._contour_pipeline = DetectionPipeline()

        self._worker = DetectionWorker(
            image=self._current_image,
            method=method,
            yolo_detector=self._yolo_detector if method == "yolo" else None,
            contour_pipeline=self._contour_pipeline if method == "contour" else None,
            hybrid_pipeline=self._hybrid_pipeline if method == "hybrid" else None,
        )
        self._worker_thread = QThread()
        self._worker.moveToThread(self._worker_thread)
        self._worker.detection_complete.connect(self._on_detection_complete)
        self._worker.error_occurred.connect(self._on_detection_error)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker_thread.started.connect(self._worker.run)
        self._worker_thread.start()

    def _on_detection_complete(self, result) -> None:
        try:
            from src.pipeline.detection_classification_pipeline import (
                DetectionClassificationOutcome,
            )
            if isinstance(result, DetectionClassificationOutcome):
                self._show_hybrid_result(result)
            elif isinstance(result, YOLOResult):
                self._show_yolo_result(result)
            elif isinstance(result, DetectionResult):
                self._show_contour_result(result)
            self._notification.show_success("Detection complete!")
        except Exception as exc:
            self._notification.show_error(f"Display error: {exc}")
        finally:
            self._lock_controls(False)

    def _on_detection_error(self, msg: str) -> None:
        self._notification.show_error(f"Detection failed: {msg}")
        self._lock_controls(False)

    # ------------------------------------------------------------------
    # Batch — folder picker
    # ------------------------------------------------------------------

    def _batch_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Image Folder", _DATASET_DIR
        )
        if not folder:
            return
        images = self._collect_images(Path(folder))
        if not images:
            self._notification.show_warning("No images found in selected folder.")
            return
        self._start_batch(images)

    # ------------------------------------------------------------------
    # Batch — ALL datasets
    # ------------------------------------------------------------------

    def _batch_all(self) -> None:
        """Scan entire datasets/ folder recursively and process everything."""
        base = Path(_DATASET_DIR)
        images = self._collect_images(base)
        if not images:
            self._notification.show_warning("No images found in datasets/ folder.")
            return
        self._notification.show_info(
            f"Found {len(images)} images in ALL datasets — starting…"
        )
        self._start_batch(images)

    # ------------------------------------------------------------------
    # Shared batch launcher
    # ------------------------------------------------------------------

    def _start_batch(self, images: List[Path]) -> None:
        method = "hybrid" if self._method_combo.currentIndex() == 1 else "yolo"

        # Init engines
        if method == "yolo" and self._yolo_detector is None:
            try:
                self._yolo_detector = self._make_yolo()
            except Exception as exc:
                self._notification.show_error(f"YOLO init failed: {exc}")
                return
        if method == "hybrid" and self._hybrid_pipeline is None:
            try:
                from src.pipeline.detection_classification_pipeline import (
                    DetectionClassificationPipeline,
                )
                self._hybrid_pipeline = DetectionClassificationPipeline()
                self._hybrid_pipeline.detector.initialize()
            except Exception as exc:
                self._notification.show_error(f"Hybrid init failed: {exc}")
                return
        if self._contour_pipeline is None:
            self._contour_pipeline = DetectionPipeline()

        self._batch_total      = len(images)
        self._batch_detections = 0
        self._batch_errors     = 0

        self._progress.setRange(0, self._batch_total)
        self._progress.setValue(0)
        self._progress.setVisible(True)
        self._progress_label.setText(f"0 / {self._batch_total}")
        self._lock_controls(True)
        self._stop_btn.setEnabled(True)

        self._info_text.setText(
            f"Running {method.upper()} on {self._batch_total} images…\n"
            f"Please wait — this may take a few minutes."
        )

        self._batch_worker = BatchWorker(
            images=images,
            method=method,
            yolo_detector=self._yolo_detector if method == "yolo" else None,
            contour_pipeline=self._contour_pipeline if method == "contour" else None,
            hybrid_pipeline=self._hybrid_pipeline if method == "hybrid" else None,
        )
        self._batch_thread = QThread()
        self._batch_worker.moveToThread(self._batch_thread)

        self._batch_worker.progress.connect(self._on_batch_progress)
        self._batch_worker.finished.connect(self._on_batch_finished)
        self._batch_worker.finished.connect(self._batch_thread.quit)
        self._batch_thread.started.connect(self._batch_worker.run)

        self._batch_thread.start()

    def _stop_batch(self) -> None:
        if self._batch_worker:
            self._batch_worker.stop()
        self._notification.show_warning("Stopping batch…")
        self._stop_btn.setEnabled(False)

    def _on_batch_progress(self, done: int, total: int) -> None:
        self._progress.setValue(done)
        self._progress_label.setText(f"{done} / {total}")

    def _on_batch_finished(self, total: int, detections: int, errors: int, elapsed: float) -> None:
        self._progress.setVisible(False)
        self._progress_label.setText("")
        self._lock_controls(False)
        self._stop_btn.setEnabled(False)

        method = "YOLO" if self._method_combo.currentIndex() == 0 else "CONTOUR"
        avg = detections / max(total - errors, 1)
        mins, secs = divmod(int(elapsed), 60)

        summary = "\n".join([
            "=" * 42,
            "  FULL DATASET BATCH RESULTS",
            "=" * 42,
            f"  Method          : {method}",
            f"  Images processed: {total}",
            f"  Total objects   : {detections}",
            f"  Avg per image   : {avg:.1f}",
            f"  Errors          : {errors}",
            f"  Time elapsed    : {mins}m {secs}s",
            "=" * 42,
        ])
        self._info_text.setText(summary)
        self._notification.show_success(
            f"Done! {detections} objects detected in {total} images ({mins}m {secs}s)"
        )

    # ------------------------------------------------------------------
    # Result display
    # ------------------------------------------------------------------

    def _show_hybrid_result(self, outcome) -> None:
        """Display result from the hybrid RF-DETR + classifier pipeline."""
        if outcome.annotated is not None:
            self._result_viewer.display_cv_image(outcome.annotated)
        det = outcome.detection_result
        lines = [
            "Hybrid Detection Results (RF-DETR + Classifier)", "=" * 48,
            f"Detections   : {det.detection_count}",
            f"Inference    : {det.inference_time_ms:.1f} ms",
            f"Model        : {det.model_name}", "-" * 48,
        ]
        for d in det.detections[:15]:
            vote = outcome.classifier_votes.get(d.object_id, {})
            conf_str = f"{d.confidence:.0%}"
            cls_note = ""
            if vote:
                cls_note = (
                    f"  [cls: {vote['classifier']} {vote['probability']:.0%}]"
                )
            lines.append(
                f"{d.class_name:<22} {conf_str}  "
                f"[{d.x},{d.y} {d.width}×{d.height}]{cls_note}"
            )
        if det.detection_count > 15:
            lines.append(f"… and {det.detection_count - 15} more")
        self._info_text.setText("\n".join(lines))

    def _show_yolo_result(self, result: YOLOResult) -> None:
        visualizer = YOLOVisualizer()
        annotated = visualizer.draw(self._current_image.copy(), result)
        self._result_viewer.display_cv_image(annotated)
        lines = [
            "YOLO Detection Results", "=" * 38,
            f"Model        : {result.model_name}",
            f"Device       : {result.inference_device}",
            f"Inference    : {result.inference_time_ms:.1f} ms",
            f"Detections   : {result.detection_count}", "-" * 38,
        ]
        for det in result.detections[:15]:
            lines.append(
                f"{det.class_name:<20} {det.confidence:>5.0%}  "
                f"[{det.x},{det.y} {det.width}×{det.height}]"
            )
        if result.detection_count > 15:
            lines.append(f"… and {result.detection_count - 15} more")
        self._info_text.setText("\n".join(lines))

    def _show_contour_result(self, result: DetectionResult) -> None:
        if self._contour_pipeline:
            annotated = self._contour_pipeline.annotate(
                self._current_image.copy(), result
            )
            self._result_viewer.display_cv_image(annotated)
        lines = [
            "Contour Detection Results", "=" * 38,
            f"Objects      : {result.object_count}",
            f"Time         : {result.processing_time_ms:.1f} ms", "-" * 38,
        ]
        for obj in result.detected_objects[:15]:
            b = obj.bbox
            lines.append(
                f"Object {obj.object_id:<3}  area={obj.area:.0f} px²  "
                f"[{b.x},{b.y} {b.width}×{b.height}]"
            )
        if result.object_count > 15:
            lines.append(f"… and {result.object_count - 15} more")
        self._info_text.setText("\n".join(lines))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_yolo(self) -> YOLODetector:
        cfg = YOLOConfig(
            confidence_threshold=self._conf_spin.value(),
            iou_threshold=self._iou_spin.value(),
            imgsz=self._imgsz_spin.value(),
            allow_download=False,
        )
        det = YOLODetector(cfg)
        det.initialize()
        return det

    @staticmethod
    def _collect_images(folder: Path) -> List[Path]:
        images = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            images.extend(folder.rglob(ext))
        return sorted(images)

    def _lock_controls(self, locked: bool) -> None:
        self._open_btn.setEnabled(not locked)
        self._detect_btn.setEnabled(not locked and self._current_image is not None)
        self._batch_btn.setEnabled(not locked)
        self._all_btn.setEnabled(not locked)
        if not locked:
            self._progress.setVisible(False)
            self._progress_label.setText("")
