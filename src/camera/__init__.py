"""
src/camera/__init__.py
======================
Public API for the camera and media acquisition subpackage.

Importing from ``src.camera`` gives access to every class and exception
needed for Phase 2 without requiring callers to know the internal file
layout.

Typical usage
-------------
    from src.camera import CameraManager, VideoSource, ImageSource, FrameManager
    from src.camera import (
        CameraModuleError,
        CameraInitializationError,
        CameraReadError,
        VideoSourceError,
        ImageSourceError,
        FrameAcquisitionError,
    )
    from src.camera import CameraConfig

The ``FrameMetadata`` dataclass is also re-exported for callers that need
to type-hint against the metadata structure.
"""

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
from src.camera.camera_config import CameraConfig

# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------
from src.camera.exceptions import (
    CameraModuleError,
    CameraInitializationError,
    CameraReadError,
    VideoSourceError,
    ImageSourceError,
    FrameAcquisitionError,
)

# ---------------------------------------------------------------------------
# Acquisition classes
# ---------------------------------------------------------------------------
from src.camera.camera_manager import CameraManager
from src.camera.video_source import VideoSource
from src.camera.image_source import ImageSource

# ---------------------------------------------------------------------------
# Frame management
# ---------------------------------------------------------------------------
from src.camera.frame_manager import FrameManager, FrameMetadata

# ---------------------------------------------------------------------------
# Package-level __all__ — controls `from src.camera import *`
# ---------------------------------------------------------------------------
__all__ = [
    # Configuration
    "CameraConfig",
    # Exceptions
    "CameraModuleError",
    "CameraInitializationError",
    "CameraReadError",
    "VideoSourceError",
    "ImageSourceError",
    "FrameAcquisitionError",
    # Acquisition
    "CameraManager",
    "VideoSource",
    "ImageSource",
    # Frame management
    "FrameManager",
    "FrameMetadata",
]
