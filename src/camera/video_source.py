"""
src/camera/video_source.py
==========================
Recorded video file acquisition for the Real-Time Object Detection and
Measurement system.

Responsibilities
----------------
* Open and validate recorded video files via cv2.VideoCapture.
* Read frames sequentially from the video stream.
* Provide playback metadata (FPS, frame count, duration, dimensions).
* Support seeking to arbitrary frame positions.
* Detect end-of-file conditions cleanly.
* Release file resources reliably.

This class handles *acquisition only*.  No frame processing, annotation,
or display logic belongs here — those live in later phases or the preview
utility module.

Usage
-----
    from src.camera.video_source import VideoSource

    source = VideoSource()
    source.open_video("path/to/clip.mp4")

    info = source.get_video_info()
    print(info)

    while True:
        frame = source.read_frame()
        if frame is None:
            break          # end of file
        # pass to FrameManager ...

    source.release()

Context-manager usage (preferred)::

    with VideoSource() as source:
        source.open_video("clip.mp4")
        while True:
            frame = source.read_frame()
            if frame is None:
                break
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.camera.camera_config import CameraConfig
from src.camera.exceptions import VideoSourceError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class VideoSource:
    """
    Opens and reads frames from a recorded video file.

    Parameters
    ----------
    None — the file path is supplied to :meth:`open_video`.

    Raises
    ------
    VideoSourceError
        Raised by :meth:`open_video` for invalid paths, unsupported formats,
        or files that OpenCV cannot decode.
    VideoSourceError
        Raised by :meth:`seek_frame` when the target frame number is out of
        range.
    """

    def __init__(self) -> None:
        self._capture: Optional[cv2.VideoCapture] = None
        self._file_path: Optional[Path] = None
        self._total_frames: int = 0
        self._fps: float = 0.0
        self._width: int = 0
        self._height: int = 0
        self._is_eof: bool = False

        logger.debug("VideoSource instance created.")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def open_video(self, file_path: str | Path) -> None:
        """
        Open a video file for sequential frame reading.

        Validates the path and extension before handing off to OpenCV.  If
        a video was already open it is released before opening the new one.

        Parameters
        ----------
        file_path : str or Path
            Absolute or relative path to the video file.

        Raises
        ------
        VideoSourceError
            * Path does not exist on the filesystem.
            * File extension is not in ``CameraConfig.SUPPORTED_VIDEO_EXTENSIONS``.
            * OpenCV cannot open or decode the file.
        """
        path = Path(file_path).resolve()

        # --- path existence check ---
        if not path.exists():
            msg = f"Video file not found: '{path}'"
            logger.error(msg)
            raise VideoSourceError(msg)

        if not path.is_file():
            msg = f"Path is not a file: '{path}'"
            logger.error(msg)
            raise VideoSourceError(msg)

        # --- extension check ---
        ext = path.suffix.lower()
        if ext not in CameraConfig.SUPPORTED_VIDEO_EXTENSIONS:
            msg = (
                f"Unsupported video format '{ext}'. "
                f"Supported: {CameraConfig.SUPPORTED_VIDEO_EXTENSIONS}"
            )
            logger.error(msg)
            raise VideoSourceError(msg)

        # --- release any previously open file ---
        if self._capture is not None:
            self.release()

        logger.info("Opening video file: '%s'", path)
        self._capture = cv2.VideoCapture(str(path))

        if not self._capture.isOpened():
            self._capture.release()
            self._capture = None
            msg = (
                f"OpenCV could not open video file '{path}'. "
                "The file may be corrupted or use an unsupported codec."
            )
            logger.error(msg)
            raise VideoSourceError(msg)

        # Cache metadata
        self._file_path = path
        self._fps = self._capture.get(cv2.CAP_PROP_FPS)
        self._total_frames = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._is_eof = False

        # Guard against cameras / streams that report 0 FPS
        if self._fps <= 0.0:
            logger.warning(
                "Video reports FPS=%.1f; using default %.1f.",
                self._fps, CameraConfig.DEFAULT_VIDEO_FPS,
            )
            self._fps = CameraConfig.DEFAULT_VIDEO_FPS

        logger.info(
            "Video opened: '%s' | %dx%d | %.2f FPS | %d frames | %.2f s",
            path.name,
            self._width, self._height,
            self._fps,
            self._total_frames,
            self.get_duration(),
        )

    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read and return the next frame from the video file.

        Returns
        -------
        numpy.ndarray or None
            BGR frame array with dtype ``uint8``, or ``None`` when the video
            has reached end-of-file or is not open.
        """
        if self._capture is None or not self._capture.isOpened():
            logger.warning("read_frame() called but no video is open.")
            return None

        if self._is_eof:
            return None

        ret: bool
        frame: Optional[np.ndarray]
        ret, frame = self._capture.read()

        if not ret or frame is None or frame.size == 0:
            self._is_eof = True
            logger.info(
                "End of video reached: '%s'",
                self._file_path.name if self._file_path else "unknown",
            )
            return None

        return frame  # type: ignore[return-value]

    def get_video_info(self) -> dict:
        """
        Return a dictionary of video file metadata.

        Returns
        -------
        dict
            Keys: ``filename``, ``width``, ``height``, ``fps``,
            ``total_frames``, ``duration_seconds``, ``is_opened``,
            ``is_eof``, ``current_frame``.

        Notes
        -----
        Returns placeholder zeros/empty strings if no video is open.
        """
        if self._file_path is None or self._capture is None:
            return {
                "filename": "",
                "width": 0,
                "height": 0,
                "fps": 0.0,
                "total_frames": 0,
                "duration_seconds": 0.0,
                "is_opened": False,
                "is_eof": self._is_eof,
                "current_frame": 0,
            }

        return {
            "filename": self._file_path.name,
            "width": self._width,
            "height": self._height,
            "fps": self._fps,
            "total_frames": self._total_frames,
            "duration_seconds": self.get_duration(),
            "is_opened": self._capture.isOpened(),
            "is_eof": self._is_eof,
            "current_frame": self.get_current_position(),
        }

    def get_fps(self) -> float:
        """
        Return the frames-per-second of the open video.

        Returns
        -------
        float
            FPS value, or 0.0 if no video is open.
        """
        return self._fps

    def get_frame_count(self) -> int:
        """
        Return the total number of frames in the open video.

        Returns
        -------
        int
            Frame count, or 0 if no video is open.
        """
        return self._total_frames

    def get_duration(self) -> float:
        """
        Return the total duration of the video in seconds.

        Returns
        -------
        float
            Duration = ``total_frames / fps``, or 0.0 when FPS is unknown.
        """
        if self._fps > 0 and self._total_frames > 0:
            return self._total_frames / self._fps
        return 0.0

    def get_current_position(self) -> int:
        """
        Return the index of the frame that will be read *next*.

        Returns
        -------
        int
            Zero-based frame index, or 0 if no video is open.
        """
        if self._capture is None or not self._capture.isOpened():
            return 0
        return int(self._capture.get(cv2.CAP_PROP_POS_FRAMES))

    def seek_frame(self, frame_number: int) -> None:
        """
        Seek to a specific frame index in the video.

        After a successful seek the next :meth:`read_frame` call returns the
        frame at ``frame_number``.

        Parameters
        ----------
        frame_number : int
            Zero-based index of the target frame.

        Raises
        ------
        VideoSourceError
            * No video is currently open.
            * ``frame_number`` is negative or >= ``total_frames``.
        """
        if self._capture is None or not self._capture.isOpened():
            msg = "seek_frame() called but no video is open."
            logger.error(msg)
            raise VideoSourceError(msg)

        if frame_number < 0 or (
            self._total_frames > 0 and frame_number >= self._total_frames
        ):
            msg = (
                f"Frame number {frame_number} is out of range "
                f"[0, {self._total_frames - 1}]."
            )
            logger.error(msg)
            raise VideoSourceError(msg)

        self._capture.set(cv2.CAP_PROP_POS_FRAMES, float(frame_number))
        self._is_eof = False
        logger.debug("Seeked to frame %d.", frame_number)

    def release(self) -> None:
        """
        Release the video file and free all associated resources.

        Safe to call when no video is open — silently ignored.
        """
        if self._capture is not None:
            if self._capture.isOpened():
                self._capture.release()
                logger.info(
                    "Video file released: '%s'",
                    self._file_path.name if self._file_path else "unknown",
                )
            self._capture = None

        self._file_path = None
        self._total_frames = 0
        self._fps = 0.0
        self._width = 0
        self._height = 0
        self._is_eof = False

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "VideoSource":
        """Return self; open_video() must be called explicitly."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Release the video file on context exit."""
        self.release()
        return False

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        if self._file_path is None:
            return "<VideoSource no-file>"
        opened = self._capture is not None and self._capture.isOpened()
        return (
            f"<VideoSource file='{self._file_path.name}' "
            f"{self._width}x{self._height} "
            f"{self._fps:.2f}fps "
            f"frames={self._total_frames} "
            f"opened={opened} eof={self._is_eof}>"
        )
