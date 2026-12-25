"""
pipeline_worker.py
==================
QObject bridge between the GUI and the (Qt-free) ``PipelineManager``.

The worker lives in its own QThread.  Camera frames are submitted
through the ``submit_frame`` slot (queued cross-thread call) and fully
processed off the GUI thread.  Results are emitted back as the
``result_ready`` signal (queued to the GUI thread).

This keeps *all* CV processing off the main Qt event loop — the Phase 9
LiveDetectionPage previously ran the contour pipeline inside a signal
handler on the GUI thread, which blocked the UI.
"""

import logging
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from src.pipeline import PipelineManager, PipelineResult

logger = logging.getLogger(__name__)


class PipelineWorker(QObject):
    """
    GUI-thread bridge for :class:`PipelineManager`.

    Signals
    -------
    result_ready : PipelineResult
        A processed frame result (emitted from the pipeline thread).
    stats_ready : dict
        Periodic processing statistics.
    error_occurred : str
        Pipeline-level error.
    finished :
        Worker stopped.
    """

    result_ready = Signal(object)
    stats_ready = Signal(dict)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(
        self,
        queue_size: int = 3,
        drop_policy: str = "drop_oldest",
        max_processing_width: int = 0,
        max_processing_height: int = 0,
        detection_method: str = "contour",
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._manager = PipelineManager(
            queue_size=queue_size,
            drop_policy=drop_policy,
            max_processing_width=max_processing_width,
            max_processing_height=max_processing_height,
            detection_method=detection_method,
        )
        self._manager.add_result_callback(self._on_result)

    # ------------------------------------------------------------------
    # Slots (invoked via queued connections from the camera thread)
    # ------------------------------------------------------------------

    @Slot(np.ndarray)
    def submit_frame(self, frame: np.ndarray) -> None:
        """Queue a camera frame for full off-GUI processing."""
        self._manager.submit_frame(frame)

    @Slot(str)
    def set_detection_method(self, method: str) -> None:
        """Switch detection method at runtime."""
        try:
            self._manager.set_detection_method(method)
        except ValueError as e:
            self.error_occurred.emit(str(e))

    @Slot(str, bool)
    def set_stage_enabled(self, stage: str, enabled: bool) -> None:
        """Enable/disable a pipeline stage at runtime."""
        try:
            self._manager.set_stage_enabled(stage, enabled)
        except ValueError as e:
            self.error_occurred.emit(str(e))

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @Slot()
    def start(self) -> None:
        """Start the pipeline (called on thread start)."""
        self._manager.start()
        self.stats_ready.emit(self._manager.get_stats())

    def stop(self) -> None:
        """Stop the pipeline and release resources."""
        self._manager.stop()
        self.finished.emit()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _on_result(self, result: PipelineResult) -> None:
        """Called in the pipeline thread; re-emit as a Qt signal."""
        self.result_ready.emit(result)
        self.stats_ready.emit(self._manager.get_stats())
        if result.error:
            self.error_occurred.emit(result.error)

    @property
    def manager(self) -> PipelineManager:
        """Direct access for tests and advanced use."""
        return self._manager
