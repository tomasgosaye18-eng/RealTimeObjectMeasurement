"""
camera_worker.py
================
Background worker for camera acquisition (Phase 11 revision).

Changes from Phase 2 original
-------------------------------
1. Rolling-window FPS (configurable, defaults to 2 s).  Avoids the
   lifetime-average drift that caused FPS to trend to infinity or zero
   over long sessions.
2. FPS update interval configurable (default every 10 frames).
3. Restart counter reset when ``run()`` is called so FPS resets after
   camera reconnect.
"""

import time
from collections import deque
from typing import Deque, Optional

import numpy as np
from PySide6.QtCore import QObject, Signal, QThread

from src.camera import CameraManager
from src.camera.exceptions import CameraModuleError


class CameraWorker(QObject):
    """
    Background worker for continuous camera frame acquisition.

    Runs in a separate QThread to avoid blocking the GUI.

    Parameters
    ----------
    camera_index : int
        Camera device index (default 0).
    fps_window_seconds : float
        Rolling window for FPS computation.  Default 2.0 seconds.
    fps_update_every : int
        Emit ``fps_updated`` every *N* frames.  Default 10.

    Signals
    -------
    frame_ready : np.ndarray
        Emitted for each acquired frame.
    fps_updated : float
        Emitted with rolling-window FPS every ``fps_update_every`` frames.
    error_occurred : str
        Emitted on a non-recoverable camera error.
    finished :
        Emitted when the worker stops.
    """

    frame_ready = Signal(np.ndarray)
    fps_updated = Signal(float)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(
        self,
        camera_index: int = 0,
        fps_window_seconds: float = 2.0,
        fps_update_every: int = 10,
    ) -> None:
        super().__init__()
        self._camera_index = camera_index
        self._fps_window = max(0.5, float(fps_window_seconds))
        self._fps_update_every = max(1, int(fps_update_every))

        self._running = False
        self._camera: Optional[CameraManager] = None

    def run(self) -> None:
        """Main acquisition loop — called by QThread.started."""
        self._running = True

        # Rolling timestamp deque for FPS computation
        frame_times: Deque[float] = deque()
        frame_count = 0
        rolling_fps = 0.0

        try:
            self._camera = CameraManager(camera_index=self._camera_index)
            self._camera.open_camera()

            while self._running:
                frame = self._camera.read_frame()

                if frame is None:
                    QThread.msleep(1)
                    continue

                now = time.time()
                frame_times.append(now)
                frame_count += 1

                # Discard timestamps outside the rolling window
                cutoff = now - self._fps_window
                while frame_times and frame_times[0] < cutoff:
                    frame_times.popleft()

                # Compute rolling FPS
                n = len(frame_times)
                if n >= 2:
                    span = frame_times[-1] - frame_times[0]
                    if span > 0:
                        rolling_fps = (n - 1) / span

                self.frame_ready.emit(frame.copy())

                if frame_count % self._fps_update_every == 0 and rolling_fps > 0:
                    self.fps_updated.emit(rolling_fps)

                QThread.msleep(1)

        except CameraModuleError as e:
            self.error_occurred.emit(f"Camera error: {e}")
        except Exception as e:
            self.error_occurred.emit(f"Unexpected camera error: {e}")
        finally:
            if self._camera is not None:
                self._camera.release()
                self._camera = None
            self._running = False
            self.finished.emit()

    def stop(self) -> None:
        """Signal the loop to exit on the next iteration."""
        self._running = False
