"""
src/camera/image_source.py
==========================
Static image file acquisition for the Real-Time Object Detection and
Measurement system.

Responsibilities
----------------
* Load a single static image from disk using OpenCV.
* Validate the file path and extension before attempting to read.
* Return the image as a NumPy array in BGR format (OpenCV convention).
* Expose image dimensions and basic metadata.
* Release the in-memory image on request or when garbage-collected.

This class handles *acquisition only*.  No colour-space conversion,
resizing, enhancement, or annotation belongs here.

Usage
-----
    from src.camera.image_source import ImageSource

    source = ImageSource()
    source.load_image("photo.jpg")

    image = source.get_image()          # numpy ndarray, BGR, uint8
    info  = source.get_image_info()     # dict with width/height/channels/...

    source.release()

Context-manager usage (preferred)::

    with ImageSource() as source:
        source.load_image("photo.png")
        image = source.get_image()
        info  = source.get_image_info()
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.camera.camera_config import CameraConfig
from src.camera.exceptions import ImageSourceError
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)


class ImageSource:
    """
    Loads and holds a single static image from disk.

    Parameters
    ----------
    None — the file path is supplied to :meth:`load_image`.

    Raises
    ------
    ImageSourceError
        Raised by :meth:`load_image` for invalid paths, unsupported formats,
        or files that OpenCV cannot decode.
    ImageSourceError
        Raised by :meth:`get_image` when no image has been loaded yet.
    """

    def __init__(self) -> None:
        self._image: Optional[np.ndarray] = None
        self._file_path: Optional[Path] = None

        logger.debug("ImageSource instance created.")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def load_image(self, file_path: str | Path) -> None:
        """
        Load a static image file into memory.

        Any previously loaded image is discarded before the new one is read.

        Parameters
        ----------
        file_path : str or Path
            Absolute or relative path to the image file.

        Raises
        ------
        ImageSourceError
            * Path does not exist on the filesystem.
            * Path points to a directory rather than a file.
            * File extension is not in ``CameraConfig.SUPPORTED_IMAGE_EXTENSIONS``.
            * ``cv2.imread`` returns ``None`` (unreadable or corrupt file).
        """
        path = Path(file_path).resolve()

        # --- path existence check ---
        if not path.exists():
            msg = f"Image file not found: '{path}'"
            logger.error(msg)
            raise ImageSourceError(msg)

        if not path.is_file():
            msg = f"Path is not a file: '{path}'"
            logger.error(msg)
            raise ImageSourceError(msg)

        # --- extension check ---
        ext = path.suffix.lower()
        if ext not in CameraConfig.SUPPORTED_IMAGE_EXTENSIONS:
            msg = (
                f"Unsupported image format '{ext}'. "
                f"Supported: {CameraConfig.SUPPORTED_IMAGE_EXTENSIONS}"
            )
            logger.error(msg)
            raise ImageSourceError(msg)

        # --- discard any previously loaded image ---
        self._image = None
        self._file_path = None

        logger.info("Loading image: '%s'", path)

        # cv2.imread returns None for unreadable / corrupt files
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if image is None:
            msg = (
                f"OpenCV could not read image '{path}'. "
                "The file may be corrupted, empty, or use an unsupported encoding."
            )
            logger.error(msg)
            raise ImageSourceError(msg)

        self._image = image
        self._file_path = path

        h, w = image.shape[:2]
        channels = image.shape[2] if image.ndim == 3 else 1
        logger.info(
            "Image loaded: '%s' | %dx%d | %d channel(s) | dtype=%s",
            path.name, w, h, channels, image.dtype,
        )

    def get_image(self) -> np.ndarray:
        """
        Return the currently loaded image as a NumPy array.

        The returned array is a **view** of the internal buffer — callers
        that need to modify the image should call ``.copy()`` first.

        Returns
        -------
        numpy.ndarray
            BGR image array with dtype ``uint8``.

        Raises
        ------
        ImageSourceError
            When no image has been loaded via :meth:`load_image`.
        """
        if self._image is None:
            msg = "get_image() called but no image has been loaded. Call load_image() first."
            logger.error(msg)
            raise ImageSourceError(msg)

        return self._image

    def get_image_info(self) -> dict:
        """
        Return a dictionary of metadata for the currently loaded image.

        Returns
        -------
        dict
            Keys: ``filename``, ``width``, ``height``, ``channels``,
            ``dtype``, ``file_size_bytes``, ``is_loaded``.

        Notes
        -----
        Returns placeholder values when no image is loaded.
        """
        if self._image is None or self._file_path is None:
            return {
                "filename": "",
                "width": 0,
                "height": 0,
                "channels": 0,
                "dtype": "",
                "file_size_bytes": 0,
                "is_loaded": False,
            }

        h, w = self._image.shape[:2]
        channels = self._image.shape[2] if self._image.ndim == 3 else 1

        return {
            "filename": self._file_path.name,
            "width": w,
            "height": h,
            "channels": channels,
            "dtype": str(self._image.dtype),
            "file_size_bytes": self._file_path.stat().st_size,
            "is_loaded": True,
        }

    def release(self) -> None:
        """
        Release the in-memory image and clear all internal state.

        Safe to call when no image is loaded — silently ignored.
        """
        if self._image is not None:
            logger.info(
                "Image released: '%s'",
                self._file_path.name if self._file_path else "unknown",
            )
        self._image = None
        self._file_path = None

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "ImageSource":
        """Return self; :meth:`load_image` must be called explicitly."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Release the image on context exit."""
        self.release()
        return False

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        if self._image is None:
            return "<ImageSource no-image>"
        h, w = self._image.shape[:2]
        channels = self._image.shape[2] if self._image.ndim == 3 else 1
        return (
            f"<ImageSource file='{self._file_path.name}' "
            f"{w}x{h} channels={channels} dtype={self._image.dtype}>"
        )
