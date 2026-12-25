"""
src/camera/camera_manager.py
=============================
Webcam device management for the Real-Time Object Detection and Measurement
system.

Responsibilities
----------------
* Open and configure a physical camera device via cv2.VideoCapture.
* Verify that the requested resolution is supported; fall back gracefully.
* Capture individual frames as NumPy arrays.
* Report camera connection status and device metadata.
* Release hardware resources reliably, even on error paths.

This class handles *acquisition only*.  It does not apply any image
processing, enhancement, or annotation — those belong to later phases.

Usage
-----
    from src.camera.camera_manager import CameraManager

    manager = CameraManager(camera_index=0, width=1280, height=720)
    manager.open_camera()

    while manager.is_opened():
        frame = manager.read_frame()          # numpy ndarray, BGR
        if frame is None:
            break
        # pass frame to FrameManager or processing pipeline ...

    manager.release()

Context-manager usage (preferred)::

    with CameraManager() as manager:
        frame = manager.read_frame()
"""

import logging
from typing import Optional

import cv2
import numpy as np

from src.camera.camera_config import CameraConfig
from src.camera.exceptions import CameraInitializationError, CameraReadError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class CameraManager:
    """
    Manages a single webcam device using cv2.VideoCapture.

    Parameters
    ----------
    camera_index : int, optional
        OS-assigned camera index (default: ``CameraConfig.DEFAULT_CAMERA_INDEX``).
    width : int, optional
        Requested frame width in pixels (default: ``CameraConfig.DEFAULT_CAMERA_WIDTH``).
    height : int, optional
        Requested frame height in pixels (default: ``CameraConfig.DEFAULT_CAMERA_HEIGHT``).

    Raises
    ------
    CameraInitializationError
        Raised by :meth:`open_camera` when the device cannot be opened.
    CameraReadError
        Raised by :meth:`read_frame` after too many consecutive failures.
    """

    def __init__(
        self,
        camera_index: int = CameraConfig.DEFAULT_CAMERA_INDEX,
        width: int = CameraConfig.DEFAULT_CAMERA_WIDTH,
        height: int = CameraConfig.DEFAULT_CAMERA_HEIGHT,
    ) -> None:
        self._camera_index: int = camera_index
        self._requested_width: int = width
        self._requested_height: int = height

        self._capture: Optional[cv2.VideoCapture] = None
        self._actual_width: int = 0
        self._actual_height: int = 0
        self._consecutive_failures: int = 0

        logger.debug(
            "CameraManager created (index=%d, requested=%dx%d).",
            camera_index, width, height,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def open_camera(self) -> None:
        """
        Open the camera device and apply the requested resolution.

        If the device cannot be opened, a ``CameraInitializationError`` is
        raised immediately — the application can catch it and decide whether
        to try a different index, switch to a video file, or abort.

        If the requested resolution is not accepted by the driver, the method
        falls back to ``CameraConfig.FALLBACK_CAMERA_WIDTH × FALLBACK_CAMERA_HEIGHT``
        and logs a warning rather than raising.

        Raises
        ------
        CameraInitializationError
            When ``cv2.VideoCapture.isOpened()`` returns False after open.
        """
        if self._capture is not None and self._capture.isOpened():
            logger.debug("open_camera() called but camera is already open.")
            return

        logger.info(
            "Opening camera device (index=%d)...", self._camera_index
        )
        self._capture = cv2.VideoCapture(self._camera_index)

        if not self._capture.isOpened():
            self._capture.release()
            self._capture = None
            msg = (
                f"Camera index {self._camera_index} could not be opened. "
                "Verify the device is connected and not in use by another process."
            )
            logger.error(msg)
            raise CameraInitializationError(msg)

        # Apply buffer size to minimise latency
        self._capture.set(cv2.CAP_PROP_BUFFERSIZE, CameraConfig.CAMERA_BUFFER_SIZE)

        # Request the desired resolution
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._requested_width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._requested_height)

        # Read back what the driver actually accepted
        self._actual_width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._actual_height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Check whether the driver accepted the requested resolution
        if (
            self._actual_width != self._requested_width
            or self._actual_height != self._requested_height
        ):
            logger.warning(
                "Requested resolution %dx%d not supported; "
                "driver set %dx%d.",
                self._requested_width, self._requested_height,
                self._actual_width, self._actual_height,
            )
            # If the driver returned zeros or nonsense values, force fallback
            if self._actual_width <= 0 or self._actual_height <= 0:
                self._capture.set(
                    cv2.CAP_PROP_FRAME_WIDTH, CameraConfig.FALLBACK_CAMERA_WIDTH
                )
                self._capture.set(
                    cv2.CAP_PROP_FRAME_HEIGHT, CameraConfig.FALLBACK_CAMERA_HEIGHT
                )
                self._actual_width = int(
                    self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
                )
                self._actual_height = int(
                    self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )
                logger.warning(
                    "Fell back to %dx%d.",
                    self._actual_width, self._actual_height,
                )

        self._consecutive_failures = 0
        logger.info(
            "Camera opened successfully (index=%d, resolution=%dx%d, FPS=%.1f).",
            self._camera_index,
            self._actual_width,
            self._actual_height,
            self._capture.get(cv2.CAP_PROP_FPS),
        )

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Capture and return one frame from the open camera.

        Returns
        -------
        numpy.ndarray or None
            BGR frame array with shape ``(height, width, 3)`` and dtype
            ``uint8``, or ``None`` if the camera is not open.

        Raises
        ------
        CameraReadError
            When consecutive read failures exceed
            ``CameraConfig.MAX_READ_FAILURES``.
        """
        if self._capture is None or not self._capture.isOpened():
            logger.warning("read_frame() called but camera is not open.")
            return None

        ret: bool
        frame: Optional[np.ndarray]
        ret, frame = self._capture.read()

        if not ret or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            logger.warning(
                "Frame read failed (attempt %d/%d).",
                self._consecutive_failures,
                CameraConfig.MAX_READ_FAILURES,
            )
            if self._consecutive_failures >= CameraConfig.MAX_READ_FAILURES:
                msg = (
                    f"Camera read failed {self._consecutive_failures} times "
                    "consecutively. The device may have been disconnected."
                )
                logger.error(msg)
                raise CameraReadError(msg)
            return None

        self._consecutive_failures = 0
        return frame  # type: ignore[return-value]

    def is_opened(self) -> bool:
        """
        Return True when the camera device is currently open and ready.

        Returns
        -------
        bool
        """
        return self._capture is not None and self._capture.isOpened()

    def get_camera_info(self) -> dict:
        """
        Return a dictionary of current camera properties.

        The dictionary is populated with live values from cv2 when the
        camera is open, or with zeros / defaults otherwise.

        Returns
        -------
        dict
            Keys: ``camera_index``, ``is_opened``, ``width``, ``height``,
            ``fps``, ``backend``, ``requested_width``, ``requested_height``.
        """
        if self._capture is not None and self._capture.isOpened():
            fps = self._capture.get(cv2.CAP_PROP_FPS)
            backend = self._capture.getBackendName()
            width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        else:
            fps = 0.0
            backend = "N/A"
            width = 0
            height = 0

        return {
            "camera_index": self._camera_index,
            "is_opened": self.is_opened(),
            "width": width,
            "height": height,
            "fps": fps,
            "backend": backend,
            "requested_width": self._requested_width,
            "requested_height": self._requested_height,
        }

    def release(self) -> None:
        """
        Release the camera device and free all associated resources.

        Safe to call even when the camera is already closed — subsequent
        calls are silently ignored.
        """
        if self._capture is not None:
            if self._capture.isOpened():
                self._capture.release()
                logger.info(
                    "Camera (index=%d) released.", self._camera_index
                )
            self._capture = None
        else:
            logger.debug("release() called but no camera was open.")

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "CameraManager":
        """Open the camera when used as a context manager."""
        self.open_camera()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Release the camera on context exit, suppressing no exceptions."""
        self.release()
        return False  # do not suppress exceptions

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        status = "open" if self.is_opened() else "closed"
        return (
            f"<CameraManager index={self._camera_index} "
            f"resolution={self._actual_width}x{self._actual_height} "
            f"status={status}>"
        )
