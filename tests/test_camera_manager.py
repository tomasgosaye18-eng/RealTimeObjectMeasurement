"""
tests/test_camera_manager.py
=============================
Unit tests for src/camera/camera_manager.py

All tests use mocks for cv2.VideoCapture so no physical webcam is required.
Hardware-dependent integration tests are clearly marked and skipped
automatically when no camera is available.

Run
---
    pytest tests/test_camera_manager.py -v
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.camera.camera_manager import CameraManager
from src.camera.camera_config import CameraConfig
from src.camera.exceptions import CameraInitializationError, CameraReadError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_capture(
    is_opened: bool = True,
    read_success: bool = True,
    frame_width: int = 1280,
    frame_height: int = 720,
    fps: float = 30.0,
    backend: str = "MSMF",
) -> MagicMock:
    """Return a fully configured mock cv2.VideoCapture object."""
    cap = MagicMock()
    cap.isOpened.return_value = is_opened
    cap.getBackendName.return_value = backend

    # Simulate a valid BGR frame
    dummy_frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    cap.read.return_value = (read_success, dummy_frame if read_success else None)

    def _get_side_effect(prop_id):
        mapping = {
            3: float(frame_width),   # CAP_PROP_FRAME_WIDTH
            4: float(frame_height),  # CAP_PROP_FRAME_HEIGHT
            5: fps,                  # CAP_PROP_FPS
        }
        return mapping.get(prop_id, 0.0)

    cap.get.side_effect = _get_side_effect
    cap.set.return_value = True
    return cap


# ---------------------------------------------------------------------------
# TestCameraManagerInitialisation
# ---------------------------------------------------------------------------

class TestCameraManagerInitialisation:
    """Tests covering object construction and default values."""

    def test_default_construction(self):
        """CameraManager can be constructed with no arguments."""
        manager = CameraManager()
        assert manager is not None

    def test_default_index(self):
        """Default camera index matches CameraConfig."""
        manager = CameraManager()
        assert manager._camera_index == CameraConfig.DEFAULT_CAMERA_INDEX

    def test_default_resolution(self):
        """Default width and height match CameraConfig defaults."""
        manager = CameraManager()
        assert manager._requested_width == CameraConfig.DEFAULT_CAMERA_WIDTH
        assert manager._requested_height == CameraConfig.DEFAULT_CAMERA_HEIGHT

    def test_custom_parameters(self):
        """Constructor stores custom index and resolution."""
        manager = CameraManager(camera_index=2, width=640, height=480)
        assert manager._camera_index == 2
        assert manager._requested_width == 640
        assert manager._requested_height == 480

    def test_not_opened_before_open_camera(self):
        """Camera reports closed before open_camera() is called."""
        manager = CameraManager()
        assert manager.is_opened() is False

    def test_repr_when_closed(self):
        """__repr__ does not raise when camera is closed."""
        manager = CameraManager()
        r = repr(manager)
        assert "closed" in r


# ---------------------------------------------------------------------------
# TestOpenCamera
# ---------------------------------------------------------------------------

class TestOpenCamera:
    """Tests for the open_camera() method."""

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_open_camera_success(self, mock_vc_class):
        """open_camera() sets is_opened() to True on success."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        manager.open_camera()
        assert manager.is_opened() is True

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_open_camera_raises_on_failure(self, mock_vc_class):
        """open_camera() raises CameraInitializationError when device unavailable."""
        mock_cap = _make_mock_capture(is_opened=False)
        mock_vc_class.return_value = mock_cap
        manager = CameraManager(camera_index=99)
        with pytest.raises(CameraInitializationError):
            manager.open_camera()

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_open_camera_idempotent(self, mock_vc_class):
        """Calling open_camera() twice does not create a second capture."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        manager.open_camera()
        manager.open_camera()          # second call must be a no-op
        assert mock_vc_class.call_count == 1

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_open_camera_stores_actual_resolution(self, mock_vc_class):
        """open_camera() records the resolution accepted by the driver."""
        mock_vc_class.return_value = _make_mock_capture(
            frame_width=1280, frame_height=720
        )
        manager = CameraManager()
        manager.open_camera()
        assert manager._actual_width == 1280
        assert manager._actual_height == 720

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_open_camera_fallback_on_zero_resolution(self, mock_vc_class):
        """open_camera() triggers fallback when driver returns 0x0."""
        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.set.return_value = True

        # First two get() calls return 0 (bad resolution); subsequent calls
        # return fallback values
        call_count = {"n": 0}
        def _get(prop_id):
            call_count["n"] += 1
            if prop_id == 3:   # WIDTH
                return 0.0 if call_count["n"] <= 2 else float(CameraConfig.FALLBACK_CAMERA_WIDTH)
            if prop_id == 4:   # HEIGHT
                return 0.0 if call_count["n"] <= 2 else float(CameraConfig.FALLBACK_CAMERA_HEIGHT)
            return 30.0
        cap.get.side_effect = _get
        mock_vc_class.return_value = cap

        manager = CameraManager()
        manager.open_camera()
        # After fallback the stored dimensions must be non-zero
        assert manager._actual_width > 0
        assert manager._actual_height > 0


# ---------------------------------------------------------------------------
# TestReadFrame
# ---------------------------------------------------------------------------

class TestReadFrame:
    """Tests for the read_frame() method."""

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_read_frame_returns_ndarray(self, mock_vc_class):
        """read_frame() returns a NumPy array when the camera is open."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        manager.open_camera()
        frame = manager.read_frame()
        assert isinstance(frame, np.ndarray)

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_read_frame_returns_none_when_closed(self, mock_vc_class):
        """read_frame() returns None when camera is not open."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        # Do not call open_camera()
        result = manager.read_frame()
        assert result is None

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_read_frame_shape(self, mock_vc_class):
        """Returned frame has correct (height, width, 3) shape."""
        mock_vc_class.return_value = _make_mock_capture(
            frame_width=640, frame_height=480
        )
        manager = CameraManager()
        manager.open_camera()
        frame = manager.read_frame()
        assert frame.shape == (480, 640, 3)

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_read_frame_dtype_uint8(self, mock_vc_class):
        """Returned frame has dtype uint8."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        manager.open_camera()
        frame = manager.read_frame()
        assert frame.dtype == np.uint8

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_read_frame_failure_increments_counter(self, mock_vc_class):
        """Failed reads increment the consecutive failure counter."""
        cap = _make_mock_capture(read_success=False)
        cap.read.return_value = (False, None)
        mock_vc_class.return_value = cap
        manager = CameraManager()
        manager.open_camera()
        manager.read_frame()
        assert manager._consecutive_failures == 1

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_read_frame_raises_after_max_failures(self, mock_vc_class):
        """CameraReadError is raised after MAX_READ_FAILURES consecutive failures."""
        cap = _make_mock_capture()
        cap.read.return_value = (False, None)
        mock_vc_class.return_value = cap
        manager = CameraManager()
        manager.open_camera()
        with pytest.raises(CameraReadError):
            for _ in range(CameraConfig.MAX_READ_FAILURES + 1):
                manager.read_frame()

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_read_frame_resets_failure_counter_on_success(self, mock_vc_class):
        """A successful read resets the failure counter to zero."""
        cap = _make_mock_capture()
        # Fail once, then succeed
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        cap.read.side_effect = [(False, None), (True, dummy)]
        mock_vc_class.return_value = cap
        manager = CameraManager()
        manager.open_camera()
        manager.read_frame()           # failure
        assert manager._consecutive_failures == 1
        manager.read_frame()           # success
        assert manager._consecutive_failures == 0


# ---------------------------------------------------------------------------
# TestCameraInfo
# ---------------------------------------------------------------------------

class TestCameraInfo:
    """Tests for the get_camera_info() method."""

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_camera_info_keys(self, mock_vc_class):
        """get_camera_info() returns all required keys."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        manager.open_camera()
        info = manager.get_camera_info()
        for key in ("camera_index", "is_opened", "width", "height",
                    "fps", "backend", "requested_width", "requested_height"):
            assert key in info, f"Key '{key}' missing from camera_info"

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_camera_info_when_closed(self, mock_vc_class):
        """get_camera_info() returns is_opened=False when camera is closed."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        info = manager.get_camera_info()
        assert info["is_opened"] is False
        assert info["width"] == 0
        assert info["height"] == 0

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_camera_info_index_matches(self, mock_vc_class):
        """camera_info['camera_index'] matches the constructed index."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager(camera_index=2)
        info = manager.get_camera_info()
        assert info["camera_index"] == 2


# ---------------------------------------------------------------------------
# TestRelease
# ---------------------------------------------------------------------------

class TestRelease:
    """Tests for the release() method."""

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_release_closes_camera(self, mock_vc_class):
        """release() sets is_opened() to False."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        manager.open_camera()
        assert manager.is_opened() is True
        manager.release()
        assert manager.is_opened() is False

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_release_calls_cv2_release(self, mock_vc_class):
        """release() calls cv2.VideoCapture.release() exactly once."""
        mock_cap = _make_mock_capture()
        mock_vc_class.return_value = mock_cap
        manager = CameraManager()
        manager.open_camera()
        manager.release()
        mock_cap.release.assert_called_once()

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_release_idempotent(self, mock_vc_class):
        """Calling release() twice does not raise."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        manager.open_camera()
        manager.release()
        manager.release()   # must not raise
        assert manager.is_opened() is False

    def test_release_before_open_does_not_raise(self):
        """release() on a never-opened manager must not raise."""
        manager = CameraManager()
        manager.release()   # must not raise


# ---------------------------------------------------------------------------
# TestContextManager
# ---------------------------------------------------------------------------

class TestContextManager:
    """Tests for __enter__ / __exit__ context-manager protocol."""

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_context_manager_opens_and_closes(self, mock_vc_class):
        """'with CameraManager()' opens camera on entry and releases on exit."""
        mock_vc_class.return_value = _make_mock_capture()
        with CameraManager() as manager:
            assert manager.is_opened() is True
        assert manager.is_opened() is False

    @patch("src.camera.camera_manager.cv2.VideoCapture")
    def test_context_manager_releases_on_exception(self, mock_vc_class):
        """Camera is released even when an exception is raised inside 'with'."""
        mock_vc_class.return_value = _make_mock_capture()
        manager = CameraManager()
        try:
            with manager:
                raise RuntimeError("simulated error")
        except RuntimeError:
            pass
        assert manager.is_opened() is False


# ---------------------------------------------------------------------------
# Integration test (skipped when no hardware camera is present)
# ---------------------------------------------------------------------------

def _camera_available() -> bool:
    """Return True if a physical camera is accessible at index 0."""
    import cv2 as _cv2
    cap = _cv2.VideoCapture(0)
    opened = cap.isOpened()
    cap.release()
    return opened


@pytest.mark.skipif(
    not _camera_available(),
    reason="No physical webcam available on this machine.",
)
class TestCameraManagerIntegration:
    """Optional integration tests that require a real webcam (index 0)."""

    def test_real_camera_opens(self):
        """Real camera at index 0 opens successfully."""
        manager = CameraManager(camera_index=0)
        manager.open_camera()
        assert manager.is_opened() is True
        manager.release()

    def test_real_camera_reads_frame(self):
        """Real camera returns a valid BGR frame."""
        with CameraManager(camera_index=0) as manager:
            frame = manager.read_frame()
        assert frame is not None
        assert isinstance(frame, np.ndarray)
        assert frame.ndim == 3
        assert frame.dtype == np.uint8

    def test_real_camera_info(self):
        """Real camera returns non-zero width and height in info dict."""
        with CameraManager(camera_index=0) as manager:
            info = manager.get_camera_info()
        assert info["width"] > 0
        assert info["height"] > 0
