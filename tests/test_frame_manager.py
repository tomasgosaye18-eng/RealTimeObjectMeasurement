"""
tests/test_frame_manager.py
============================
Unit tests for src/camera/frame_manager.py

No hardware, files, or external fixtures are required — all test frames are
created in memory with NumPy.

Run
---
    pytest tests/test_frame_manager.py -v
"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.camera.frame_manager import FrameManager, FrameMetadata
from src.camera.exceptions import FrameAcquisitionError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_frame(width: int = 640, height: int = 480, channels: int = 3) -> np.ndarray:
    """Return a valid BGR uint8 frame filled with a mid-grey value."""
    if channels == 3:
        return np.full((height, width, 3), 128, dtype=np.uint8)
    return np.full((height, width), 128, dtype=np.uint8)


# ---------------------------------------------------------------------------
# TestFrameManagerUpdate — validation and storage
# ---------------------------------------------------------------------------

class TestFrameManagerUpdate:
    """Tests for the update() method: validation rules and storage."""

    def test_update_valid_bgr_frame(self):
        """update() accepts a valid H×W×3 uint8 frame."""
        fm = FrameManager()
        frame = _make_frame()
        meta = fm.update(frame)
        assert isinstance(meta, FrameMetadata)

    def test_update_valid_grayscale_frame(self):
        """update() accepts a valid H×W uint8 grayscale frame."""
        fm = FrameManager()
        frame = _make_frame(channels=1)
        meta = fm.update(frame)
        assert meta.channels == 1

    def test_update_raises_on_none(self):
        """update() raises FrameAcquisitionError when frame is None."""
        fm = FrameManager()
        with pytest.raises(FrameAcquisitionError, match="None"):
            fm.update(None)

    def test_update_raises_on_non_ndarray(self):
        """update() raises FrameAcquisitionError for non-ndarray input."""
        fm = FrameManager()
        with pytest.raises(FrameAcquisitionError, match="numpy.ndarray"):
            fm.update([[1, 2], [3, 4]])   # plain Python list

    def test_update_raises_on_empty_array(self):
        """update() raises FrameAcquisitionError for a zero-size array."""
        fm = FrameManager()
        with pytest.raises(FrameAcquisitionError, match="empty"):
            fm.update(np.array([], dtype=np.uint8))

    def test_update_raises_on_1d_array(self):
        """update() raises FrameAcquisitionError for a 1-D array."""
        fm = FrameManager()
        with pytest.raises(FrameAcquisitionError):
            fm.update(np.zeros(100, dtype=np.uint8))

    def test_update_raises_on_4d_array(self):
        """update() raises FrameAcquisitionError for a 4-D array."""
        fm = FrameManager()
        with pytest.raises(FrameAcquisitionError):
            fm.update(np.zeros((2, 480, 640, 3), dtype=np.uint8))

    def test_update_raises_on_float_dtype(self):
        """update() raises FrameAcquisitionError for float32 frames."""
        fm = FrameManager()
        with pytest.raises(FrameAcquisitionError, match="uint8"):
            fm.update(np.zeros((480, 640, 3), dtype=np.float32))

    def test_update_raises_on_uint16_dtype(self):
        """update() raises FrameAcquisitionError for uint16 frames."""
        fm = FrameManager()
        with pytest.raises(FrameAcquisitionError, match="uint8"):
            fm.update(np.zeros((480, 640, 3), dtype=np.uint16))

    def test_update_increments_frame_index(self):
        """Frame index increments by 1 on each successful update()."""
        fm = FrameManager()
        for expected in range(1, 6):
            meta = fm.update(_make_frame())
            assert meta.frame_index == expected

    def test_update_does_not_modify_frame(self):
        """update() does not alter the pixel values of the stored frame."""
        fm = FrameManager()
        frame = _make_frame()
        original_copy = frame.copy()
        fm.update(frame)
        np.testing.assert_array_equal(fm.get_frame(), original_copy)


# ---------------------------------------------------------------------------
# TestFrameManagerGetFrame
# ---------------------------------------------------------------------------

class TestFrameManagerGetFrame:
    """Tests for the get_frame() method."""

    def test_get_frame_returns_stored_frame(self):
        """get_frame() returns the same array that was passed to update()."""
        fm = FrameManager()
        frame = _make_frame()
        fm.update(frame)
        result = fm.get_frame()
        # Must be the identical object (no copy)
        assert result is frame

    def test_get_frame_raises_before_update(self):
        """get_frame() raises FrameAcquisitionError when no frame is stored."""
        fm = FrameManager()
        with pytest.raises(FrameAcquisitionError, match="no frame is available"):
            fm.get_frame()

    def test_get_frame_returns_latest_frame(self):
        """get_frame() returns the most recently updated frame."""
        fm = FrameManager()
        frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
        frame2 = np.full((480, 640, 3), 255, dtype=np.uint8)
        fm.update(frame1)
        fm.update(frame2)
        np.testing.assert_array_equal(fm.get_frame(), frame2)


# ---------------------------------------------------------------------------
# TestFrameManagerMetadata
# ---------------------------------------------------------------------------

class TestFrameManagerMetadata:
    """Tests for get_metadata(), get_dimensions(), and get_channels()."""

    def test_metadata_keys(self):
        """get_metadata() returns all required keys."""
        fm = FrameManager()
        fm.update(_make_frame())
        meta = fm.get_metadata()
        for key in ("width", "height", "channels", "dtype",
                    "timestamp", "frame_index"):
            assert key in meta, f"Key '{key}' missing from metadata"

    def test_metadata_dimensions(self):
        """width and height in metadata match the frame dimensions."""
        fm = FrameManager()
        fm.update(_make_frame(width=800, height=600))
        meta = fm.get_metadata()
        assert meta["width"] == 800
        assert meta["height"] == 600

    def test_metadata_channels_bgr(self):
        """channels == 3 for a colour frame."""
        fm = FrameManager()
        fm.update(_make_frame(channels=3))
        assert fm.get_metadata()["channels"] == 3

    def test_metadata_channels_gray(self):
        """channels == 1 for a grayscale frame."""
        fm = FrameManager()
        fm.update(_make_frame(channels=1))
        assert fm.get_metadata()["channels"] == 1

    def test_metadata_dtype(self):
        """dtype in metadata is 'uint8'."""
        fm = FrameManager()
        fm.update(_make_frame())
        assert fm.get_metadata()["dtype"] == "uint8"

    def test_metadata_timestamp_recent(self):
        """timestamp is within 2 seconds of now."""
        fm = FrameManager()
        before = time.time()
        fm.update(_make_frame())
        after = time.time()
        ts = fm.get_metadata()["timestamp"]
        assert before <= ts <= after + 0.1

    def test_metadata_frame_index_matches(self):
        """frame_index in metadata matches get_frame_index()."""
        fm = FrameManager()
        fm.update(_make_frame())
        fm.update(_make_frame())
        assert fm.get_metadata()["frame_index"] == fm.get_frame_index()

    def test_metadata_empty_before_update(self):
        """get_metadata() returns all-zero/empty values before update()."""
        meta = FrameManager().get_metadata()
        assert meta["width"] == 0
        assert meta["height"] == 0
        assert meta["channels"] == 0
        assert meta["frame_index"] == 0

    def test_get_dimensions_tuple(self):
        """get_dimensions() returns (width, height) tuple."""
        fm = FrameManager()
        fm.update(_make_frame(width=1280, height=720))
        assert fm.get_dimensions() == (1280, 720)

    def test_get_dimensions_zero_before_update(self):
        """get_dimensions() returns (0, 0) before any update."""
        assert FrameManager().get_dimensions() == (0, 0)

    def test_get_channels_bgr(self):
        """get_channels() returns 3 for a BGR frame."""
        fm = FrameManager()
        fm.update(_make_frame(channels=3))
        assert fm.get_channels() == 3

    def test_get_channels_zero_before_update(self):
        """get_channels() returns 0 before any update."""
        assert FrameManager().get_channels() == 0


# ---------------------------------------------------------------------------
# TestFrameManagerHasFrame
# ---------------------------------------------------------------------------

class TestFrameManagerHasFrame:
    """Tests for the has_frame() method."""

    def test_has_frame_false_initially(self):
        """has_frame() returns False before any update."""
        assert FrameManager().has_frame() is False

    def test_has_frame_true_after_update(self):
        """has_frame() returns True after a successful update."""
        fm = FrameManager()
        fm.update(_make_frame())
        assert fm.has_frame() is True

    def test_has_frame_false_after_reset(self):
        """has_frame() returns False after reset()."""
        fm = FrameManager()
        fm.update(_make_frame())
        fm.reset()
        assert fm.has_frame() is False


# ---------------------------------------------------------------------------
# TestFrameManagerFrameIndex
# ---------------------------------------------------------------------------

class TestFrameManagerFrameIndex:
    """Tests for the get_frame_index() method."""

    def test_index_zero_initially(self):
        """Frame index starts at zero."""
        assert FrameManager().get_frame_index() == 0

    def test_index_increments_per_update(self):
        """Frame index increments exactly once per successful update."""
        fm = FrameManager()
        for i in range(1, 11):
            fm.update(_make_frame())
            assert fm.get_frame_index() == i

    def test_index_resets_after_reset(self):
        """Frame index resets to zero after reset()."""
        fm = FrameManager()
        fm.update(_make_frame())
        fm.update(_make_frame())
        fm.reset()
        assert fm.get_frame_index() == 0

    def test_index_continues_after_reset(self):
        """Frame index restarts from 1 after reset() and a new update()."""
        fm = FrameManager()
        fm.update(_make_frame())
        fm.update(_make_frame())
        fm.reset()
        fm.update(_make_frame())
        assert fm.get_frame_index() == 1


# ---------------------------------------------------------------------------
# TestFrameManagerReset
# ---------------------------------------------------------------------------

class TestFrameManagerReset:
    """Tests for the reset() method."""

    def test_reset_clears_frame(self):
        """reset() removes the stored frame."""
        fm = FrameManager()
        fm.update(_make_frame())
        fm.reset()
        assert fm._frame is None

    def test_reset_clears_metadata(self):
        """reset() removes the stored metadata."""
        fm = FrameManager()
        fm.update(_make_frame())
        fm.reset()
        assert fm._metadata is None

    def test_reset_on_empty_manager_does_not_raise(self):
        """reset() on a fresh FrameManager must not raise."""
        FrameManager().reset()

    def test_get_frame_raises_after_reset(self):
        """get_frame() raises FrameAcquisitionError after reset()."""
        fm = FrameManager()
        fm.update(_make_frame())
        fm.reset()
        with pytest.raises(FrameAcquisitionError):
            fm.get_frame()


# ---------------------------------------------------------------------------
# TestFrameMetadataDataclass
# ---------------------------------------------------------------------------

class TestFrameMetadataDataclass:
    """Tests for the FrameMetadata dataclass itself."""

    def test_default_construction(self):
        """FrameMetadata can be constructed with no arguments."""
        meta = FrameMetadata()
        assert meta.width == 0
        assert meta.height == 0
        assert meta.channels == 0
        assert meta.frame_index == 0

    def test_as_dict_keys(self):
        """as_dict() returns all expected keys."""
        meta = FrameMetadata(width=640, height=480, channels=3,
                             dtype="uint8", timestamp=0.0, frame_index=1)
        d = meta.as_dict()
        for key in ("width", "height", "channels", "dtype",
                    "timestamp", "frame_index"):
            assert key in d

    def test_as_dict_values(self):
        """as_dict() returns the correct values."""
        meta = FrameMetadata(width=1280, height=720, channels=3,
                             dtype="uint8", timestamp=12345.0, frame_index=7)
        d = meta.as_dict()
        assert d["width"] == 1280
        assert d["height"] == 720
        assert d["channels"] == 3
        assert d["dtype"] == "uint8"
        assert d["frame_index"] == 7


# ---------------------------------------------------------------------------
# TestFrameManagerRepr
# ---------------------------------------------------------------------------

class TestFrameManagerRepr:
    """Tests for the __repr__ method."""

    def test_repr_no_frame(self):
        """__repr__ returns a sensible string when no frame is stored."""
        r = repr(FrameManager())
        assert "no-frame" in r

    def test_repr_with_frame(self):
        """__repr__ includes dimensions when a frame is stored."""
        fm = FrameManager()
        fm.update(_make_frame(width=800, height=600))
        r = repr(fm)
        assert "800" in r
        assert "600" in r
