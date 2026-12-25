"""
src/camera/camera_config.py
============================
Centralised configuration constants for the camera and media acquisition
module.

Design notes
------------
* All tuneable values live here — no magic numbers are scattered across the
  camera subpackage.
* Values are plain class attributes (no instances required) so they can be
  imported and read without constructing anything.
* Where a setting already exists in ``config/settings.py`` (e.g. image
  extensions, camera index), this module re-exports or derives from it to
  keep a single source of truth at the application level while still giving
  the camera module a local, self-contained reference.

Usage
-----
    from src.camera.camera_config import CameraConfig

    cap = cv2.VideoCapture(CameraConfig.DEFAULT_CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CameraConfig.DEFAULT_CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CameraConfig.DEFAULT_CAMERA_HEIGHT)
"""

import os


class CameraConfig:
    """
    Static configuration container for the camera and media acquisition module.

    All attributes are class-level constants.  Instantiation is not required
    and is intentionally not prevented — callers may import the class directly.
    """

    # ------------------------------------------------------------------
    # Camera device defaults
    # ------------------------------------------------------------------

    #: Default camera device index passed to cv2.VideoCapture().
    DEFAULT_CAMERA_INDEX: int = int(os.getenv("CAMERA_INDEX", "0"))

    #: Requested capture width in pixels.
    DEFAULT_CAMERA_WIDTH: int = 1280

    #: Requested capture height in pixels.
    DEFAULT_CAMERA_HEIGHT: int = 720

    #: Fallback width when the requested resolution is not supported.
    FALLBACK_CAMERA_WIDTH: int = 640

    #: Fallback height when the requested resolution is not supported.
    FALLBACK_CAMERA_HEIGHT: int = 480

    #: Internal OpenCV capture buffer size (number of frames buffered).
    #: Keeping this at 1 minimises latency for real-time preview.
    CAMERA_BUFFER_SIZE: int = 1

    # ------------------------------------------------------------------
    # Frame retrieval settings
    # ------------------------------------------------------------------

    #: Maximum consecutive read failures before raising CameraReadError.
    MAX_READ_FAILURES: int = 5

    #: Timeout in seconds to wait while attempting to open a camera device.
    #: OpenCV does not expose a native timeout; this value is used by
    #: application-level retry logic.
    CAMERA_OPEN_TIMEOUT_SECONDS: float = 5.0

    # ------------------------------------------------------------------
    # Supported file extensions
    # ------------------------------------------------------------------

    #: Lowercase extensions recognised as static images.
    SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tiff",
        ".tif",
    )

    #: Lowercase extensions recognised as recorded video files.
    SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".wmv",
        ".flv",
        ".webm",
        ".m4v",
    )

    # ------------------------------------------------------------------
    # Video playback defaults
    # ------------------------------------------------------------------

    #: Default frames-per-second assumed when a video reports 0 FPS.
    DEFAULT_VIDEO_FPS: float = 25.0

    #: Minimum sensible FPS value; anything below this is treated as invalid.
    MIN_VIDEO_FPS: float = 1.0

    # ------------------------------------------------------------------
    # Preview window settings (development / manual verification only)
    # ------------------------------------------------------------------

    #: OpenCV window name used by the development preview.
    PREVIEW_WINDOW_NAME: str = "Camera Preview — Phase 2"

    #: Keyboard key code for quitting the preview (q / Q).
    KEY_QUIT: int = ord("q")

    #: Keyboard key code for saving the current frame (s / S).
    KEY_SAVE: int = ord("s")

    #: Keyboard key code for pausing / resuming video playback (p / P).
    KEY_PAUSE: int = ord("p")

    #: ESC key code.
    KEY_ESC: int = 27

    #: cv2.waitKey delay in milliseconds between frames during preview.
    #: 1 ms gives maximum throughput; increase if CPU usage is too high.
    PREVIEW_WAIT_MS: int = 1
