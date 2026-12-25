"""
src/camera/frame_manager.py
============================
Frame validation, metadata extraction, and storage for the Real-Time Object
Detection and Measurement system.

Responsibilities
----------------
* Accept raw frames from CameraManager, VideoSource, or ImageSource.
* Validate that each incoming frame is a well-formed NumPy array.
* Extract and cache structured metadata (dimensions, channels, dtype,
  timestamp).
* Store the latest valid frame so downstream modules can access it.
* Return frames in a consistent BGR uint8 format for OpenCV compatibility.

This class does *not* modify pixel data.  It is a lightweight adapter
between acquisition sources and the processing pipeline that will be built
in later phases.

Usage
-----
    from src.camera.frame_manager import FrameManager
    from src.camera.camera_manager import CameraManager

    manager = CameraManager()
    manager.open_camera()

    fm = FrameManager()

    while True:
        raw = manager.read_frame()
        if raw is None:
            break

        fm.update(raw)                     # validate and store
        frame = fm.get_frame()             # retrieve stored frame
        meta  = fm.get_metadata()          # retrieve metadata dict

    manager.release()
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.camera.exceptions import FrameAcquisitionError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Metadata container
# ---------------------------------------------------------------------------

@dataclass
class FrameMetadata:
    """
    Structured metadata for a single video frame.

    Attributes
    ----------
    width : int
        Frame width in pixels.
    height : int
        Frame height in pixels.
    channels : int
        Number of colour channels (3 for BGR, 1 for grayscale).
    dtype : str
        NumPy dtype string (e.g. ``"uint8"``).
    timestamp : float
        Unix timestamp (seconds since epoch) recorded when :meth:`FrameManager.update`
        was called.  Useful for frame-rate estimation and latency measurement.
    frame_index : int
        Monotonically increasing counter incremented on each successful
        :meth:`FrameManager.update` call.  Resets to zero when
        :meth:`FrameManager.reset` is called.
    """

    width: int = 0
    height: int = 0
    channels: int = 0
    dtype: str = ""
    timestamp: float = field(default_factory=time.time)
    frame_index: int = 0

    def as_dict(self) -> dict:
        """Return a plain-dict representation of the metadata."""
        return {
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "dtype": self.dtype,
            "timestamp": self.timestamp,
            "frame_index": self.frame_index,
        }


# ---------------------------------------------------------------------------
# FrameManager
# ---------------------------------------------------------------------------

class FrameManager:
    """
    Validates, stores, and provides metadata for the latest video frame.

    A single ``FrameManager`` instance is intended to be shared across the
    acquisition loop.  Call :meth:`update` each time a new raw frame arrives,
    then retrieve the validated frame via :meth:`get_frame` and its metadata
    via :meth:`get_metadata`.

    Raises
    ------
    FrameAcquisitionError
        Raised by :meth:`update` when the supplied frame fails validation.
    FrameAcquisitionError
        Raised by :meth:`get_frame` when no valid frame has been stored yet.
    """

    def __init__(self) -> None:
        self._frame: Optional[np.ndarray] = None
        self._metadata: Optional[FrameMetadata] = None
        self._frame_counter: int = 0

        logger.debug("FrameManager instance created.")

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def update(self, frame: np.ndarray) -> FrameMetadata:
        """
        Validate *frame* and store it as the latest available frame.

        Parameters
        ----------
        frame : numpy.ndarray
            Raw BGR frame from a camera, video, or image source.

        Returns
        -------
        FrameMetadata
            Metadata extracted from the validated frame.

        Raises
        ------
        FrameAcquisitionError
            * ``frame`` is ``None``.
            * ``frame`` is not a NumPy ndarray.
            * ``frame`` has zero size or no dimensions.
            * ``frame`` shape is not 2-D (grayscale) or 3-D (colour).
            * ``frame`` dtype is not ``uint8``.
        """
        self._validate_frame(frame)

        self._frame_counter += 1
        h, w = frame.shape[:2]
        channels = frame.shape[2] if frame.ndim == 3 else 1

        metadata = FrameMetadata(
            width=w,
            height=h,
            channels=channels,
            dtype=str(frame.dtype),
            timestamp=time.time(),
            frame_index=self._frame_counter,
        )

        self._frame = frame
        self._metadata = metadata

        logger.debug(
            "Frame #%d stored: %dx%d %dch dtype=%s",
            self._frame_counter, w, h, channels, frame.dtype,
        )
        return metadata

    def get_frame(self) -> np.ndarray:
        """
        Return the most recently stored valid frame.

        The returned array is the same object that was passed to
        :meth:`update` — callers that need to mutate the data must call
        ``.copy()`` first to avoid modifying the internally stored frame.

        Returns
        -------
        numpy.ndarray
            Latest BGR frame, dtype ``uint8``.

        Raises
        ------
        FrameAcquisitionError
            When no frame has been stored yet (i.e. :meth:`update` has never
            been called successfully).
        """
        if self._frame is None:
            msg = (
                "get_frame() called but no frame is available. "
                "Call update() with a valid frame first."
            )
            logger.error(msg)
            raise FrameAcquisitionError(msg)

        return self._frame

    def get_metadata(self) -> dict:
        """
        Return metadata for the most recently stored frame as a plain dict.

        Returns
        -------
        dict
            Keys: ``width``, ``height``, ``channels``, ``dtype``,
            ``timestamp``, ``frame_index``.
            Returns all-zero/empty values if no frame has been stored.
        """
        if self._metadata is None:
            return FrameMetadata().as_dict()

        return self._metadata.as_dict()

    def has_frame(self) -> bool:
        """
        Return True when at least one valid frame has been stored.

        Returns
        -------
        bool
        """
        return self._frame is not None

    def get_dimensions(self) -> tuple[int, int]:
        """
        Return ``(width, height)`` of the current frame.

        Returns
        -------
        tuple[int, int]
            ``(0, 0)`` when no frame is available.
        """
        if self._metadata is None:
            return (0, 0)
        return (self._metadata.width, self._metadata.height)

    def get_channels(self) -> int:
        """
        Return the number of colour channels in the current frame.

        Returns
        -------
        int
            ``0`` when no frame is available.
        """
        if self._metadata is None:
            return 0
        return self._metadata.channels

    def get_frame_index(self) -> int:
        """
        Return the monotonically increasing index of the current frame.

        Returns
        -------
        int
            ``0`` when no frame has been stored.
        """
        return self._frame_counter

    def reset(self) -> None:
        """
        Clear the stored frame, metadata, and frame counter.

        After calling reset the manager behaves as if it were newly created.
        """
        self._frame = None
        self._metadata = None
        self._frame_counter = 0
        logger.debug("FrameManager reset.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_frame(frame: object) -> None:
        """
        Raise FrameAcquisitionError if *frame* is not a valid BGR image array.

        Parameters
        ----------
        frame : object
            Value to validate.

        Raises
        ------
        FrameAcquisitionError
        """
        if frame is None:
            raise FrameAcquisitionError(
                "Frame validation failed: received None."
            )

        if not isinstance(frame, np.ndarray):
            raise FrameAcquisitionError(
                f"Frame validation failed: expected numpy.ndarray, "
                f"got {type(frame).__name__}."
            )

        if frame.size == 0 or frame.ndim == 0:
            raise FrameAcquisitionError(
                "Frame validation failed: array is empty (size=0)."
            )

        if frame.ndim not in (2, 3):
            raise FrameAcquisitionError(
                f"Frame validation failed: expected 2-D or 3-D array, "
                f"got {frame.ndim}-D."
            )

        if frame.dtype != np.uint8:
            raise FrameAcquisitionError(
                f"Frame validation failed: expected dtype uint8, "
                f"got {frame.dtype}. "
                "Convert the frame before passing it to FrameManager."
            )

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        if self._metadata is None:
            return "<FrameManager no-frame>"
        m = self._metadata
        return (
            f"<FrameManager frame#{m.frame_index} "
            f"{m.width}x{m.height} "
            f"ch={m.channels} dtype={m.dtype}>"
        )
