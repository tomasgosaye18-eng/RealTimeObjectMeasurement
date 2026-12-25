"""
tests/test_video_source.py
===========================
Unit tests for src/camera/video_source.py

All tests use temporary files or mocks — no real video hardware is needed.
Where OpenCV cannot create a fully valid video file from scratch, the tests
patch cv2.VideoCapture directly.

Run
---
    pytest tests/test_video_source.py -v
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.camera.video_source import VideoSource
from src.camera.camera_config import CameraConfig
from src.camera.exceptions import VideoSourceError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_capture(
    is_opened: bool = True,
    fps: float = 30.0,
    total_frames: int = 100,
    width: int = 640,
    height: int = 480,
    read_frames: int = 3,          # number of successful reads before EOF
) -> MagicMock:
    """Return a cv2.VideoCapture mock configured with the supplied values."""
    cap = MagicMock()
    cap.isOpened.return_value = is_opened

    dummy = np.zeros((height, width, 3), dtype=np.uint8)
    reads_remaining = {"n": read_frames}
    pos = {"frame": 0}

    def _read():
        if reads_remaining["n"] > 0:
            reads_remaining["n"] -= 1
            pos["frame"] += 1
            return (True, dummy.copy())
        return (False, None)

    cap.read.side_effect = lambda: _read()

    def _get(prop_id):
        mapping = {
            5:  fps,
            7:  float(total_frames),
            3:  float(width),
            4:  float(height),
            1:  float(pos["frame"]),   # CAP_PROP_POS_FRAMES
        }
        return mapping.get(prop_id, 0.0)

    cap.get.side_effect = _get
    cap.set.return_value = True
    return cap


def _write_minimal_video(path: Path, width: int = 64, height: int = 48, frames: int = 5) -> bool:
    """
    Attempt to write a minimal MP4 to *path* using OpenCV.

    Returns True on success, False if the codec is unavailable on this
    platform (so the calling test can skip gracefully).
    """
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    if not writer.isOpened():
        return False
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    return path.exists() and path.stat().st_size > 0


# ---------------------------------------------------------------------------
# TestVideoSourceOpenVideo
# ---------------------------------------------------------------------------

class TestVideoSourceOpenVideo:
    """Tests for the open_video() method — path and format validation."""

    def test_raises_on_nonexistent_file(self, tmp_path):
        """VideoSourceError raised for a path that does not exist."""
        source = VideoSource()
        with pytest.raises(VideoSourceError, match="not found"):
            source.open_video(tmp_path / "ghost.mp4")

    def test_raises_on_unsupported_extension(self, tmp_path):
        """VideoSourceError raised for an unsupported file extension."""
        fake = tmp_path / "clip.xyz"
        fake.write_bytes(b"\x00" * 16)
        source = VideoSource()
        with pytest.raises(VideoSourceError, match="Unsupported"):
            source.open_video(fake)

    def test_raises_on_directory(self, tmp_path):
        """VideoSourceError raised when path points to a directory."""
        source = VideoSource()
        with pytest.raises(VideoSourceError):
            source.open_video(tmp_path)

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_raises_when_opencv_cannot_open(self, mock_vc_class, tmp_path):
        """VideoSourceError raised when cv2 fails to open a valid-extension file."""
        fake = tmp_path / "corrupt.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture(is_opened=False)
        source = VideoSource()
        with pytest.raises(VideoSourceError, match="could not open"):
            source.open_video(fake)

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_open_succeeds_with_valid_file(self, mock_vc_class, tmp_path):
        """open_video() completes without error for a valid mock video."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture()
        source = VideoSource()
        source.open_video(fake)
        assert source._capture is not None

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_accepts_all_supported_extensions(self, mock_vc_class, tmp_path):
        """open_video() accepts every extension in SUPPORTED_VIDEO_EXTENSIONS."""
        for ext in CameraConfig.SUPPORTED_VIDEO_EXTENSIONS:
            mock_vc_class.return_value = _make_mock_capture()
            fake = tmp_path / f"clip{ext}"
            fake.write_bytes(b"\x00" * 32)
            source = VideoSource()
            source.open_video(fake)   # must not raise
            source.release()

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_fps_fallback_when_zero(self, mock_vc_class, tmp_path):
        """When video reports FPS=0, the default FPS is used instead."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture(fps=0.0)
        source = VideoSource()
        source.open_video(fake)
        assert source.get_fps() == CameraConfig.DEFAULT_VIDEO_FPS
        source.release()


# ---------------------------------------------------------------------------
# TestVideoSourceReadFrame
# ---------------------------------------------------------------------------

class TestVideoSourceReadFrame:
    """Tests for the read_frame() method."""

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_read_returns_ndarray(self, mock_vc_class, tmp_path):
        """read_frame() returns a NumPy array for a valid frame."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture(read_frames=5)
        source = VideoSource()
        source.open_video(fake)
        frame = source.read_frame()
        assert isinstance(frame, np.ndarray)
        source.release()

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_read_returns_none_at_eof(self, mock_vc_class, tmp_path):
        """read_frame() returns None after end-of-file."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture(read_frames=1)
        source = VideoSource()
        source.open_video(fake)
        source.read_frame()       # consume the only frame
        result = source.read_frame()
        assert result is None
        source.release()

    def test_read_returns_none_when_not_open(self):
        """read_frame() returns None when no video is open."""
        source = VideoSource()
        assert source.read_frame() is None

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_read_returns_none_after_eof_flag(self, mock_vc_class, tmp_path):
        """Subsequent reads after EOF always return None (eof flag sticky)."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture(read_frames=0)
        source = VideoSource()
        source.open_video(fake)
        for _ in range(3):
            assert source.read_frame() is None
        source.release()


# ---------------------------------------------------------------------------
# TestVideoSourceMetadata
# ---------------------------------------------------------------------------

class TestVideoSourceMetadata:
    """Tests for metadata extraction methods."""

    @patch("src.camera.video_source.cv2.VideoCapture")
    def _open_source(self, mock_vc_class, tmp_path,
                     fps=25.0, total_frames=250, width=1280, height=720):
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture(
            fps=fps, total_frames=total_frames,
            width=width, height=height,
        )
        source = VideoSource()
        source.open_video(fake)
        return source

    def test_get_fps(self, tmp_path):
        """get_fps() returns the FPS value reported by OpenCV."""
        with patch("src.camera.video_source.cv2.VideoCapture") as mock_vc:
            fake = tmp_path / "clip.mp4"
            fake.write_bytes(b"\x00" * 32)
            mock_vc.return_value = _make_mock_capture(fps=25.0)
            source = VideoSource()
            source.open_video(fake)
            assert source.get_fps() == 25.0
            source.release()

    def test_get_frame_count(self, tmp_path):
        """get_frame_count() returns the total frames from OpenCV."""
        with patch("src.camera.video_source.cv2.VideoCapture") as mock_vc:
            fake = tmp_path / "clip.mp4"
            fake.write_bytes(b"\x00" * 32)
            mock_vc.return_value = _make_mock_capture(total_frames=300)
            source = VideoSource()
            source.open_video(fake)
            assert source.get_frame_count() == 300
            source.release()

    def test_get_duration(self, tmp_path):
        """get_duration() == total_frames / fps."""
        with patch("src.camera.video_source.cv2.VideoCapture") as mock_vc:
            fake = tmp_path / "clip.mp4"
            fake.write_bytes(b"\x00" * 32)
            mock_vc.return_value = _make_mock_capture(fps=25.0, total_frames=250)
            source = VideoSource()
            source.open_video(fake)
            assert abs(source.get_duration() - 10.0) < 0.001
            source.release()

    def test_get_duration_zero_when_no_video(self):
        """get_duration() returns 0.0 when no video is open."""
        assert VideoSource().get_duration() == 0.0

    def test_get_video_info_keys(self, tmp_path):
        """get_video_info() returns all required keys."""
        with patch("src.camera.video_source.cv2.VideoCapture") as mock_vc:
            fake = tmp_path / "clip.mp4"
            fake.write_bytes(b"\x00" * 32)
            mock_vc.return_value = _make_mock_capture()
            source = VideoSource()
            source.open_video(fake)
            info = source.get_video_info()
            for key in ("filename", "width", "height", "fps",
                        "total_frames", "duration_seconds",
                        "is_opened", "is_eof", "current_frame"):
                assert key in info, f"Key '{key}' missing from video_info"
            source.release()

    def test_get_video_info_empty_when_not_open(self):
        """get_video_info() returns placeholder values when no video is open."""
        info = VideoSource().get_video_info()
        assert info["is_opened"] is False
        assert info["filename"] == ""
        assert info["width"] == 0

    def test_get_current_position_zero_when_not_open(self):
        """get_current_position() returns 0 when no video is open."""
        assert VideoSource().get_current_position() == 0


# ---------------------------------------------------------------------------
# TestVideoSourceSeek
# ---------------------------------------------------------------------------

class TestVideoSourceSeek:
    """Tests for the seek_frame() method."""

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_seek_valid_frame(self, mock_vc_class, tmp_path):
        """seek_frame() calls cv2 set() with the correct frame number."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_cap = _make_mock_capture(total_frames=100)
        mock_vc_class.return_value = mock_cap
        source = VideoSource()
        source.open_video(fake)
        source.seek_frame(50)
        # cv2.CAP_PROP_POS_FRAMES == 1
        mock_cap.set.assert_called_with(1, 50.0)
        source.release()

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_seek_clears_eof_flag(self, mock_vc_class, tmp_path):
        """seek_frame() clears the EOF flag."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture(read_frames=0, total_frames=100)
        source = VideoSource()
        source.open_video(fake)
        source.read_frame()       # triggers EOF
        assert source._is_eof is True
        source.seek_frame(0)
        assert source._is_eof is False
        source.release()

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_seek_raises_on_negative(self, mock_vc_class, tmp_path):
        """seek_frame() raises VideoSourceError for a negative frame index."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture(total_frames=100)
        source = VideoSource()
        source.open_video(fake)
        with pytest.raises(VideoSourceError):
            source.seek_frame(-1)
        source.release()

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_seek_raises_on_out_of_range(self, mock_vc_class, tmp_path):
        """seek_frame() raises VideoSourceError when frame >= total_frames."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture(total_frames=100)
        source = VideoSource()
        source.open_video(fake)
        with pytest.raises(VideoSourceError):
            source.seek_frame(100)
        source.release()

    def test_seek_raises_when_not_open(self):
        """seek_frame() raises VideoSourceError when no video is open."""
        source = VideoSource()
        with pytest.raises(VideoSourceError):
            source.seek_frame(0)


# ---------------------------------------------------------------------------
# TestVideoSourceRelease
# ---------------------------------------------------------------------------

class TestVideoSourceRelease:
    """Tests for the release() method."""

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_release_clears_state(self, mock_vc_class, tmp_path):
        """release() clears file path and resets internal state."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture()
        source = VideoSource()
        source.open_video(fake)
        source.release()
        assert source._capture is None
        assert source._file_path is None
        assert source._fps == 0.0

    def test_release_idempotent(self):
        """Calling release() on a never-opened VideoSource must not raise."""
        VideoSource().release()

    @patch("src.camera.video_source.cv2.VideoCapture")
    def test_context_manager_releases(self, mock_vc_class, tmp_path):
        """Context manager releases the video on exit."""
        fake = tmp_path / "clip.mp4"
        fake.write_bytes(b"\x00" * 32)
        mock_vc_class.return_value = _make_mock_capture()
        with VideoSource() as source:
            source.open_video(fake)
        assert source._capture is None


# ---------------------------------------------------------------------------
# Integration test (skipped if codec/file creation is unavailable)
# ---------------------------------------------------------------------------

class TestVideoSourceIntegration:
    """Integration tests using a real file written by OpenCV."""

    def test_real_video_file(self, tmp_path):
        """Read frames from a real OpenCV-written video file."""
        video_path = tmp_path / "test_clip.mp4"
        if not _write_minimal_video(video_path):
            pytest.skip("mp4v codec not available on this platform.")

        source = VideoSource()
        source.open_video(video_path)
        info = source.get_video_info()

        assert info["width"] == 64
        assert info["height"] == 48
        assert info["fps"] > 0
        assert info["total_frames"] > 0

        frames_read = 0
        while True:
            frame = source.read_frame()
            if frame is None:
                break
            assert isinstance(frame, np.ndarray)
            frames_read += 1

        source.release()
        assert frames_read > 0
