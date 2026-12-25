"""
tests/test_image_source.py
===========================
Unit tests for src/camera/image_source.py

Tests that require actual image files on disk use pytest's ``tmp_path``
fixture with images written by OpenCV (no external test assets needed).

Run
---
    pytest tests/test_image_source.py -v
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.camera.image_source import ImageSource
from src.camera.camera_config import CameraConfig
from src.camera.exceptions import ImageSourceError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_image(path: Path, width: int = 64, height: int = 48) -> bool:
    """
    Write a minimal BGR PNG/JPG to *path* using cv2.imwrite.

    Returns True on success, False if the codec cannot write this format.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Give distinct colours so the image is non-trivially black
    img[:, :, 2] = 128   # red channel
    return cv2.imwrite(str(path), img)


# ---------------------------------------------------------------------------
# TestImageSourceLoadImage — path and format validation
# ---------------------------------------------------------------------------

class TestImageSourceLoadImage:
    """Tests for the load_image() method."""

    def test_raises_on_nonexistent_file(self, tmp_path):
        """ImageSourceError raised for a path that does not exist."""
        source = ImageSource()
        with pytest.raises(ImageSourceError, match="not found"):
            source.load_image(tmp_path / "ghost.jpg")

    def test_raises_on_directory(self, tmp_path):
        """ImageSourceError raised when path points to a directory."""
        source = ImageSource()
        with pytest.raises(ImageSourceError):
            source.load_image(tmp_path)

    def test_raises_on_unsupported_extension(self, tmp_path):
        """ImageSourceError raised for an unsupported file extension."""
        fake = tmp_path / "image.xyz"
        fake.write_bytes(b"\x00" * 16)
        source = ImageSource()
        with pytest.raises(ImageSourceError, match="Unsupported"):
            source.load_image(fake)

    def test_raises_on_corrupt_file(self, tmp_path):
        """ImageSourceError raised when cv2.imread returns None."""
        # Write garbage bytes with a valid extension
        corrupt = tmp_path / "corrupt.png"
        corrupt.write_bytes(b"\x00" * 16)
        source = ImageSource()
        with pytest.raises(ImageSourceError, match="could not read"):
            source.load_image(corrupt)

    def test_load_png_success(self, tmp_path):
        """PNG file loads without error."""
        path = tmp_path / "img.png"
        assert _write_image(path), "cv2.imwrite failed — skipping"
        source = ImageSource()
        source.load_image(path)
        assert source._image is not None
        source.release()

    def test_load_jpg_success(self, tmp_path):
        """JPEG file loads without error."""
        path = tmp_path / "img.jpg"
        assert _write_image(path), "cv2.imwrite failed — skipping"
        source = ImageSource()
        source.load_image(path)
        assert source._image is not None
        source.release()

    def test_load_bmp_success(self, tmp_path):
        """BMP file loads without error."""
        path = tmp_path / "img.bmp"
        assert _write_image(path), "cv2.imwrite failed — skipping"
        source = ImageSource()
        source.load_image(path)
        assert source._image is not None
        source.release()

    def test_accepts_all_supported_extensions(self, tmp_path):
        """load_image() accepts every extension in SUPPORTED_IMAGE_EXTENSIONS."""
        # We can only write formats that cv2 supports on this platform
        writable = {".png", ".jpg", ".jpeg", ".bmp"}
        for ext in CameraConfig.SUPPORTED_IMAGE_EXTENSIONS:
            if ext not in writable:
                continue
            path = tmp_path / f"img{ext}"
            if not _write_image(path):
                continue
            source = ImageSource()
            source.load_image(path)   # must not raise
            source.release()

    def test_load_replaces_previous_image(self, tmp_path):
        """Calling load_image() twice replaces the first image."""
        path1 = tmp_path / "a.png"
        path2 = tmp_path / "b.png"
        assert _write_image(path1, width=64, height=48)
        assert _write_image(path2, width=128, height=96)
        source = ImageSource()
        source.load_image(path1)
        source.load_image(path2)
        info = source.get_image_info()
        assert info["width"] == 128
        assert info["height"] == 96
        source.release()

    def test_accepts_string_path(self, tmp_path):
        """load_image() accepts a plain string as the file path."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(str(path))   # must not raise
        source.release()


# ---------------------------------------------------------------------------
# TestImageSourceGetImage
# ---------------------------------------------------------------------------

class TestImageSourceGetImage:
    """Tests for the get_image() method."""

    def test_raises_when_no_image_loaded(self):
        """get_image() raises ImageSourceError before load_image() is called."""
        source = ImageSource()
        with pytest.raises(ImageSourceError, match="no image has been loaded"):
            source.get_image()

    def test_returns_ndarray(self, tmp_path):
        """get_image() returns a NumPy ndarray after successful load."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        img = source.get_image()
        assert isinstance(img, np.ndarray)
        source.release()

    def test_returns_bgr_uint8(self, tmp_path):
        """get_image() returns a BGR uint8 array."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        img = source.get_image()
        assert img.dtype == np.uint8
        assert img.ndim == 3        # H x W x C
        assert img.shape[2] == 3   # BGR
        source.release()

    def test_correct_dimensions(self, tmp_path):
        """get_image() returns an image with the expected width and height."""
        path = tmp_path / "img.png"
        assert _write_image(path, width=80, height=60)
        source = ImageSource()
        source.load_image(path)
        img = source.get_image()
        h, w = img.shape[:2]
        assert w == 80
        assert h == 60
        source.release()

    def test_raises_after_release(self, tmp_path):
        """get_image() raises ImageSourceError after release() is called."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        source.release()
        with pytest.raises(ImageSourceError):
            source.get_image()


# ---------------------------------------------------------------------------
# TestImageSourceGetImageInfo
# ---------------------------------------------------------------------------

class TestImageSourceGetImageInfo:
    """Tests for the get_image_info() method."""

    def test_info_keys_present(self, tmp_path):
        """get_image_info() returns all required keys."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        info = source.get_image_info()
        for key in ("filename", "width", "height", "channels",
                    "dtype", "file_size_bytes", "is_loaded"):
            assert key in info, f"Key '{key}' missing from image_info"
        source.release()

    def test_info_is_loaded_true(self, tmp_path):
        """is_loaded is True after a successful load."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        assert source.get_image_info()["is_loaded"] is True
        source.release()

    def test_info_is_loaded_false_before_load(self):
        """is_loaded is False before any image is loaded."""
        assert ImageSource().get_image_info()["is_loaded"] is False

    def test_info_dimensions_match(self, tmp_path):
        """width and height in info match the actual image dimensions."""
        path = tmp_path / "img.png"
        assert _write_image(path, width=100, height=75)
        source = ImageSource()
        source.load_image(path)
        info = source.get_image_info()
        assert info["width"] == 100
        assert info["height"] == 75
        source.release()

    def test_info_channels(self, tmp_path):
        """channels == 3 for a colour image."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        assert source.get_image_info()["channels"] == 3
        source.release()

    def test_info_dtype(self, tmp_path):
        """dtype is 'uint8' for a standard 8-bit image."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        assert source.get_image_info()["dtype"] == "uint8"
        source.release()

    def test_info_filename(self, tmp_path):
        """filename in info matches the loaded file's name."""
        path = tmp_path / "myimage.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        assert source.get_image_info()["filename"] == "myimage.png"
        source.release()

    def test_info_file_size_positive(self, tmp_path):
        """file_size_bytes is a positive integer for a real file."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        assert source.get_image_info()["file_size_bytes"] > 0
        source.release()

    def test_info_all_zeros_before_load(self):
        """All numeric fields are 0 / empty before any load."""
        info = ImageSource().get_image_info()
        assert info["width"] == 0
        assert info["height"] == 0
        assert info["channels"] == 0
        assert info["filename"] == ""


# ---------------------------------------------------------------------------
# TestImageSourceRelease
# ---------------------------------------------------------------------------

class TestImageSourceRelease:
    """Tests for the release() method."""

    def test_release_clears_image(self, tmp_path):
        """release() sets the internal image to None."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        source.release()
        assert source._image is None
        assert source._file_path is None

    def test_release_idempotent(self):
        """release() on a never-loaded ImageSource must not raise."""
        ImageSource().release()

    def test_double_release_does_not_raise(self, tmp_path):
        """Calling release() twice must not raise."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        source.load_image(path)
        source.release()
        source.release()   # must not raise


# ---------------------------------------------------------------------------
# TestImageSourceContextManager
# ---------------------------------------------------------------------------

class TestImageSourceContextManager:
    """Tests for the context-manager protocol."""

    def test_context_manager_releases_on_exit(self, tmp_path):
        """Image is released when the 'with' block exits."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        with ImageSource() as source:
            source.load_image(path)
            assert source._image is not None
        assert source._image is None

    def test_context_manager_releases_on_exception(self, tmp_path):
        """Image is released even when an exception is raised inside 'with'."""
        path = tmp_path / "img.png"
        assert _write_image(path)
        source = ImageSource()
        try:
            with source:
                source.load_image(path)
                raise RuntimeError("simulated")
        except RuntimeError:
            pass
        assert source._image is None

    def test_repr_loaded(self, tmp_path):
        """__repr__ includes filename and dimensions when image is loaded."""
        path = tmp_path / "img.png"
        assert _write_image(path, width=64, height=48)
        source = ImageSource()
        source.load_image(path)
        r = repr(source)
        assert "img.png" in r
        assert "64" in r
        source.release()

    def test_repr_no_image(self):
        """__repr__ returns a sensible string when no image is loaded."""
        r = repr(ImageSource())
        assert "no-image" in r
