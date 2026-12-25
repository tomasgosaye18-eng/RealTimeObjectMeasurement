"""
live_detection_page.py
======================
Live camera detection page with real-time processing controls.

Phase 11 revision
-----------------
All frame processing now runs in a background pipeline thread via
``PipelineWorker`` (wrapping ``src.pipeline.PipelineManager``).  The
GUI thread only receives *finished results* and displays them — the
contour/YOLO pipeline no longer blocks the Qt event loop.
"""

import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QComboBox,
    QGroupBox, QSpinBox, QCheckBox, QSplitter, QSlider, QFrame, QLineEdit
)
from PySide6.QtCore import Qt, QThread, Signal, QTimer
import threading
from typing import Optional

from ..widgets.video_viewer import VideoViewer
from ..widgets.result_panel import ResultPanel
from ..widgets.notification_widget import NotificationWidget
from ..workers.pipeline_worker import PipelineWorker
from ..styles.colors import COLORS
from ..styles.theme import SPACING
from ..utils.ui_helpers import UIHelpers

from config.settings import settings
from src.pipeline import PipelineResult


class LiveDetectionPage(QWidget):
    """
    Real-time camera stream with detection processing.

    Features:
    - Live camera feed
    - Contour or YOLO detection (off-GUI-thread)
    - Optional preprocessing and segmentation stages
    - Live measurements when calibrated
    - FPS and processing-duration display
    """

    # Cross-thread signal: (stage_name, enabled)
    # Connected to PipelineWorker.set_stage_enabled with QueuedConnection
    # so the call is safely delivered onto the worker's thread.
    _stage_toggle = Signal(str, bool)

    def __init__(self, app_controller, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._controller = app_controller

        # State
        self._camera_running = False
        self._processing_enabled = True
        self._detection_method = "hybrid"
        self._display_mode = "processed"  # "original" | "processed"

        # Pipeline worker (created on camera start)
        self._pipeline_thread: Optional[QThread] = None
        self._pipeline_worker: Optional[PipelineWorker] = None

        # Threads being torn down — kept alive until their finished signal fires
        self._dying_threads: list = []

        # Last result frame id (stale-result rejection)
        self._last_displayed_id = 0

        # Processing stats (updated by worker)
        self._processing_ms = 0.0
        self._dropped_frames = 0

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Setup UI."""
        layout = QHBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)

        # --- Left: Controls ---
        left_panel = self._create_control_panel()
        layout.addWidget(left_panel)

        # --- Center: Video viewer ---
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setSpacing(SPACING.PADDING_SMALL)
        center_layout.setContentsMargins(SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM,
                                          SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM)

        # Notification
        self._notification = NotificationWidget()
        center_layout.addWidget(self._notification)

        # Video viewer
        self._video_viewer = VideoViewer()
        center_layout.addWidget(self._video_viewer, 1)

        # Performance strip
        self._perf_label = QLabel("FPS: —    Processing: —")
        self._perf_label.setStyleSheet(
            f"color: {COLORS.TEXT_SECONDARY}; padding: 4px;"
        )
        center_layout.addWidget(self._perf_label)

        layout.addWidget(center, 1)

        # --- Right: Results ---
        self._result_panel = ResultPanel()
        self._result_panel.setMinimumWidth(300)
        self._result_panel.setMaximumWidth(340)
        layout.addWidget(self._result_panel)

    def _create_control_panel(self) -> QWidget:
        """Create left-side controls."""
        panel = QWidget()
        panel.setObjectName("liveControlPanel")
        self._control_panel_widget = panel
        panel.setFixedWidth(230)
        self._do_panel_style()

        layout = QVBoxLayout(panel)
        layout.setSpacing(SPACING.PADDING_MEDIUM)
        layout.setContentsMargins(SPACING.PADDING_MEDIUM, SPACING.PADDING_LARGE,
                                   SPACING.PADDING_MEDIUM, SPACING.PADDING_MEDIUM)

        # Page title
        title = UIHelpers.create_label("Live Detection", "heading")
        layout.addWidget(title)

        # --- Camera controls ---
        cam_group = QGroupBox("Camera")
        cam_layout = QVBoxLayout(cam_group)
        cam_layout.setSpacing(8)
        cam_layout.setContentsMargins(8, 8, 8, 8)

        # Device index inline row
        idx_row = QHBoxLayout()
        idx_row.addWidget(UIHelpers.create_label("Device Index:", "secondary"))
        self._camera_index_edit = QLineEdit(str(settings.CAMERA_INDEX))
        self._camera_index_edit.setFixedWidth(44)
        self._camera_index_edit.setMaxLength(2)
        self._camera_index_edit.setAlignment(Qt.AlignCenter)
        idx_row.addWidget(self._camera_index_edit)
        idx_row.addStretch()
        cam_layout.addLayout(idx_row)

        self._start_btn = UIHelpers.create_button("▶  Start Camera", "primary")
        self._start_btn.clicked.connect(self._start_camera)
        cam_layout.addWidget(self._start_btn)

        self._stop_btn = UIHelpers.create_button("■  Stop Camera", "danger")
        self._stop_btn.clicked.connect(self._stop_camera)
        self._stop_btn.setVisible(False)
        cam_layout.addWidget(self._stop_btn)

        layout.addWidget(cam_group)

        # --- Detection method ---
        det_group = QGroupBox("Detection Method")
        det_layout = QVBoxLayout(det_group)

        self._method_combo = QComboBox()
        self._method_combo.addItems([
            "YOLO Detection",
            "Hybrid (RF-DETR + Classifier)",
        ])
        self._method_combo.setFixedHeight(28)
        self._method_combo.setStyleSheet(
            "QComboBox { min-height: 24px; max-height: 28px; padding: 2px 8px; }"
        )
        self._method_combo.currentIndexChanged.connect(self._on_method_changed)
        det_layout.addWidget(self._method_combo)

        layout.addWidget(det_group)

        # --- Display mode ---
        disp_group = QGroupBox("Display")
        disp_layout = QVBoxLayout(disp_group)

        self._display_combo = QComboBox()
        self._display_combo.addItems(["Processed Frame", "Original Frame", "Segmentation"])
        self._display_combo.setFixedHeight(28)
        self._display_combo.setStyleSheet(
            "QComboBox { min-height: 24px; max-height: 28px; padding: 2px 8px; }"
        )
        self._display_combo.currentIndexChanged.connect(self._on_display_changed)
        disp_layout.addWidget(self._display_combo)

        layout.addWidget(disp_group)

        # --- Processing options ---
        proc_group = QGroupBox("Processing")
        proc_layout = QVBoxLayout(proc_group)

        self._measure_check = QCheckBox("Enable Measurement")
        self._measure_check.setChecked(False)
        self._measure_check.setEnabled(True)
        proc_layout.addWidget(self._measure_check)
        layout.addWidget(proc_group)

        # --- Pause ---
        self._pause_btn = UIHelpers.create_button("||  Pause Processing")
        self._pause_btn.clicked.connect(self._toggle_pause)
        self._pause_btn.setEnabled(False)
        layout.addWidget(self._pause_btn)

        layout.addStretch()

        return panel

    def _connect_signals(self) -> None:
        """Connect controller signals."""
        self._controller.calibration_changed.connect(self._on_calibration_changed)

    # ------------------------------------------------------------------ #
    # Pipeline worker management                                          #
    # ------------------------------------------------------------------ #

    def _start_pipeline(self) -> None:
        """Create and start the background pipeline worker thread."""
        if self._pipeline_thread is not None:
            return

        self._pipeline_worker = PipelineWorker(
            queue_size=settings.FRAME_QUEUE_SIZE,
            drop_policy=settings.FRAME_DROP_POLICY,
            max_processing_width=settings.MAX_PROCESSING_WIDTH,
            max_processing_height=settings.MAX_PROCESSING_HEIGHT,
            detection_method=self._detection_method,
        )
        self._pipeline_thread = QThread()

        self._pipeline_worker.moveToThread(self._pipeline_thread)
        self._pipeline_thread.started.connect(self._pipeline_worker.start)

        # Results and stats flow back to the GUI thread
        self._pipeline_worker.result_ready.connect(self._on_result_ready)
        self._pipeline_worker.stats_ready.connect(self._on_stats_ready)
        self._pipeline_worker.error_occurred.connect(
            self._notification.show_error
        )

        # Wire the stage-toggle signal to the worker's slot with a
        # QueuedConnection so toggles are safely delivered on the
        # worker's thread rather than called directly from the GUI thread.
        self._stage_toggle.connect(
            self._pipeline_worker.set_stage_enabled,
            Qt.QueuedConnection,
        )

        self._pipeline_thread.start()

    def _stop_pipeline(self) -> None:
        """Stop the pipeline worker and its thread safely, without blocking the GUI."""
        worker = self._pipeline_worker
        thread = self._pipeline_thread

        # Clear instance references immediately
        self._pipeline_worker = None
        self._pipeline_thread = None
        self._last_displayed_id = 0

        if thread is None:
            return

        # Hold a strong reference until the thread is fully dead,
        # preventing "QThread destroyed while still running".
        self._dying_threads.append((thread, worker))

        def _on_thread_finished():
            """Called on GUI thread when QThread event loop exits."""
            self._dying_threads[:] = [
                (t, w) for (t, w) in self._dying_threads if t is not thread
            ]
            try:
                if worker is not None:
                    worker.deleteLater()
                thread.deleteLater()
            except RuntimeError:
                pass

        thread.finished.connect(_on_thread_finished)

        def _teardown_in_background():
            """
            Run in a plain daemon thread so the GUI is never blocked.
            Calls manager.stop() with its full join(), then tells the
            QThread event loop to exit via thread.quit().
            """
            try:
                if worker is not None:
                    worker._manager.stop()
                thread.quit()
            except RuntimeError:
                # C++ object already deleted — nothing to do
                pass

        t = threading.Thread(target=_teardown_in_background,
                             name="pipeline-teardown", daemon=True)
        t.start()

    def _push_stage(self, stage: str, enabled: bool) -> None:
        """Propagate a stage toggle to the worker via a queued signal."""
        if self._pipeline_worker is not None:
            self._stage_toggle.emit(stage, enabled)

    # ------------------------------------------------------------------ #
    # Camera management                                                   #
    # ------------------------------------------------------------------ #

    def _start_camera(self) -> None:
        """Start the camera and processing pipeline."""
        camera_index = int(self._camera_index_edit.text() or "0")

        # Prevent double-clicks while connecting
        self._start_btn.setEnabled(False)

        try:
            self._start_pipeline()

            success = self._controller.start_camera(
                camera_index=camera_index,
                frame_callback=self._on_frame_received,
                fps_callback=self._on_fps_updated,
                error_callback=self._on_camera_error
            )
        except Exception:
            success = False

        if success:
            self._camera_running = True
            self._start_btn.setVisible(False)
            self._stop_btn.setEnabled(True)
            self._stop_btn.setVisible(True)
            self._pause_btn.setEnabled(True)
            self._video_viewer.set_status("Live")
            self._notification.show_success("Camera connected")
        else:
            self._stop_pipeline()
            # Always restore the button so the user can try again
            self._start_btn.setEnabled(True)
            self._start_btn.setVisible(True)
            self._stop_btn.setVisible(False)
            self._notification.show_error("Camera failed to start")

    def _stop_camera(self) -> None:
        """Stop the camera and pipeline."""
        self._camera_running = False
        self._stop_btn.setEnabled(False)
        self._stop_btn.setVisible(False)
        self._start_btn.setEnabled(True)
        self._start_btn.setVisible(True)
        self._pause_btn.setEnabled(False)
        self._controller.stop_camera()
        self._stop_pipeline()
        self._video_viewer.clear()
        self._notification.show_info("Camera stopped")

    def _toggle_pause(self) -> None:
        """Toggle processing pause."""
        self._processing_enabled = not self._processing_enabled

        if self._processing_enabled:
            self._pause_btn.setText("||  Pause Processing")
            self._video_viewer.unfreeze()
        else:
            self._pause_btn.setText("▶  Resume Processing")
            self._video_viewer.freeze()

    # ------------------------------------------------------------------ #
    # Frame routing                                                       #
    # ------------------------------------------------------------------ #

    def _on_frame_received(self, frame: np.ndarray) -> None:
        """
        GUI-thread slot: route the newest camera frame.

        - Always displayed immediately when 'Original Frame' is selected
          or when the annotated pipeline result lags behind.
        - Forwarded to the pipeline worker (queued, cross-thread) for
          full processing.  Outdated frames are dropped inside the
          pipeline's bounded queue when processing falls behind.
        """
        if not self._processing_enabled or not self._camera_running:
            return

        # Keep the display alive even between pipeline results
        if self._display_combo.currentIndex() == 1:
            self._video_viewer.display_frame(frame)

        if self._pipeline_worker is not None:
            self._pipeline_worker.submit_frame(frame)

    def _on_result_ready(self, result: PipelineResult) -> None:
        """
        GUI-thread slot: display a finished pipeline result.

        Stale results (older frame id than what was already shown) are
        ignored so outdated detections are never presented as current.
        """
        if not self._processing_enabled or not self._camera_running:
            return
        if result.frame_id <= self._last_displayed_id:
            return
        self._last_displayed_id = result.frame_id

        frame = result.annotated if result.annotated is not None else None
        show_original = self._display_combo.currentIndex() == 1
        show_mask = self._display_combo.currentIndex() == 2

        if show_original:
            # Original frame mode — only update the detection counter,
            # never repaint the frame (camera thread already does that
            # at full 30 FPS; repainting here causes flicker).
            self._video_viewer.update_detection_count(result.timing.object_count)
        elif show_mask:
            # Binary Mask mode — show segmentation output (white = object, black = background)
            mask = result.binary_mask
            if mask is not None:
                import cv2
                # Convert 1-channel mask to BGR so VideoViewer can display it
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                self._video_viewer.display_frame(
                    mask_bgr,
                    detection_count=result.timing.object_count,
                )
        elif frame is not None:
            self._video_viewer.display_frame(
                frame,
                detection_count=result.timing.object_count,
            )

        # Update the results panel
        det = result.detection_result
        if det is not None:
            is_calibrated = self._controller.is_calibrated()
            meas_result = None
            if self._measure_check.isChecked() and is_calibrated:
                meas_result = self._controller.measure_objects(det)

            if result.detection_method == "yolo":
                objects = []
                for d in det.detections:
                    dim = f"{d.width}×{d.height} px"
                    if meas_result is not None:
                        m = meas_result.get_measurement(d.object_id)
                        if m is not None and m.width is not None and m.height is not None:
                            dim = f"{m.width:.1f}×{m.height:.1f} {m.length_unit}"
                    objects.append({
                        "object_id": d.object_id,
                        "class_name": d.class_name,
                        "confidence": d.confidence,
                        "bbox": (d.x, d.y, d.width, d.height),
                        "dimensions": dim
                    })
                self._result_panel.display_yolo_results(objects)
            else:
                objects = []
                for obj in det.objects:
                    dim = f"{obj.bbox_width()}×{obj.bbox_height()} px"
                    if meas_result is not None:
                        m = meas_result.get_measurement(obj.object_id)
                        if m is not None and m.width is not None and m.height is not None:
                            dim = f"{m.width:.1f}×{m.height:.1f} {m.length_unit}"
                    objects.append({
                        "object_id": obj.object_id,
                        "bbox": obj.bbox.as_tuple(),
                        "dimensions": dim
                    })
                self._result_panel.display_contour_results(objects)

                # Draw measurement annotations on the frame
                if (
                    meas_result is not None
                    and frame is not None
                    and not show_original
                    and not show_mask
                ):
                    from src.measurement import MeasurementVisualizer
                    annotated = MeasurementVisualizer().draw(frame, det, meas_result)
                    self._video_viewer.display_frame(
                        annotated,
                        detection_count=result.timing.object_count,
                    )

            # Hint if measurement checked but no calibration
            if self._measure_check.isChecked() and not is_calibrated:
                self._notification.show_info(
                    "Go to Calibration page first to enable real-world measurements"
                )

        # Feed the controller's shared state
        self._controller.state.last_detection_result = det
        if result.detection_method == "yolo":
            self._controller.state.last_yolo_result = det
        self._controller.state.detection_method = result.detection_method

    def _on_stats_ready(self, stats: dict) -> None:
        """GUI-thread slot: refresh the performance strip."""
        self._processing_ms = stats.get("pipeline", {}).get("avg_ms", 0.0)
        self._dropped_frames = stats.get("frames_dropped", 0)
        self._update_perf_label()

    def _update_perf_label(self) -> None:
        fps = self._controller.state.fps
        self._perf_label.setText(
            f"FPS: {fps:.1f}    "
            f"Processing: {self._processing_ms:.0f} ms    "
            f"Dropped: {self._dropped_frames}"
        )

    # ------------------------------------------------------------------ #
    # Callbacks                                                           #
    # ------------------------------------------------------------------ #

    def _on_fps_updated(self, fps: float) -> None:
        """Handle rolling FPS from the camera worker."""
        self._controller.state.fps = fps
        self._update_perf_label()

    def _on_camera_error(self, error: str) -> None:
        """Handle camera error."""
        self._camera_running = False
        self._start_btn.setEnabled(True)
        self._start_btn.setVisible(True)
        self._stop_btn.setVisible(False)
        self._pause_btn.setEnabled(False)
        self._notification.show_error(error)
        self._controller.stop_camera()
        self._stop_pipeline()

    def _on_method_changed(self, index: int) -> None:
        """Handle detection method change."""
        self._detection_method = "hybrid" if index == 1 else "yolo"
        self._controller.state.detection_method = self._detection_method
        if self._pipeline_worker is not None:
            self._pipeline_worker.set_detection_method(self._detection_method)

    def _on_display_changed(self, index: int) -> None:
        """Handle display mode change."""
        if index == 1:
            self._display_mode = "original"
        elif index == 2:
            self._display_mode = "mask"
        else:
            self._display_mode = "processed"

    def _on_calibration_changed(self, profile) -> None:
        """Notify when calibration becomes active/inactive."""
        if profile is not None:
            self._notification.show_success("Calibration loaded — measurements active")

    def _do_panel_style(self) -> None:
        from src.gui.styles.theme_helper import current_colors
        C = current_colors()
        # Only background + border — global QSS handles all child widgets
        self._control_panel_widget.setStyleSheet(f"""
            QWidget#liveControlPanel {{
                background: {C.BACKGROUND_MEDIUM};
                border-right: 1px solid {C.BORDER_SUBTLE};
            }}
        """)
        # Style the splitter handle so it's visible and draggable
        if hasattr(self, "_splitter"):
            self._splitter.setStyleSheet(f"""
                QSplitter::handle {{
                    background: {C.BORDER_MEDIUM};
                    width: 4px;
                }}
                QSplitter::handle:hover {{
                    background: {C.ACCENT_PRIMARY};
                }}
            """)
        # _perf_label is created after the control panel — guard against
        # the initial call from _create_control_panel during __init__
        if hasattr(self, "_perf_label"):
            self._perf_label.setStyleSheet(
                f"color: {C.TEXT_SECONDARY}; padding: 4px; background: transparent;"
            )

    def refresh_colors(self, _mode: str = "") -> None:
        self._do_panel_style()

    # ------------------------------------------------------------------ #
    # Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    def cleanup(self) -> None:
        """Stop camera and pipeline when navigating away."""
        # Gate: prevent double-cleanup if called twice
        if not self._camera_running and self._pipeline_thread is None:
            return

        if self._camera_running:
            self._camera_running = False
            try:
                self._controller.stop_camera()
            except Exception:
                pass

        if self._pipeline_worker is not None or self._pipeline_thread is not None:
            self._stop_pipeline()
