"""
src/camera/exceptions.py
========================
Custom exception hierarchy for the camera and media acquisition module.

All exceptions derive from a common base ``CameraModuleError`` so callers
can catch either the specific sub-type or the entire family with a single
``except CameraModuleError`` clause.

Usage
-----
    from src.camera.exceptions import CameraInitializationError

    raise CameraInitializationError("Camera index 0 could not be opened.")
"""


# ---------------------------------------------------------------------------
# Base exception
# ---------------------------------------------------------------------------

class CameraModuleError(Exception):
    """
    Base class for all camera and media acquisition exceptions.

    All exceptions raised by the ``src.camera`` package inherit from this
    class so that callers can catch the entire family in one clause when
    fine-grained handling is not needed.
    """


# ---------------------------------------------------------------------------
# Camera exceptions
# ---------------------------------------------------------------------------

class CameraInitializationError(CameraModuleError):
    """
    Raised when a camera device cannot be opened or initialised.

    Typical causes
    --------------
    - The requested camera index does not exist on the system.
    - The camera device is already in use by another process.
    - Required OS drivers are missing or incompatible.
    - cv2.VideoCapture.open() returns False.

    Example
    -------
        raise CameraInitializationError(
            "Camera index 2 is not available on this system."
        )
    """


class CameraReadError(CameraModuleError):
    """
    Raised when a frame cannot be retrieved from an open camera.

    Typical causes
    --------------
    - The camera was disconnected mid-session.
    - cv2.VideoCapture.read() returns (False, None).
    - The captured frame array is empty or malformed.

    Example
    -------
        raise CameraReadError("Frame retrieval failed — camera may be disconnected.")
    """


# ---------------------------------------------------------------------------
# Video source exceptions
# ---------------------------------------------------------------------------

class VideoSourceError(CameraModuleError):
    """
    Raised for errors related to recorded video file sources.

    Typical causes
    --------------
    - The specified file path does not exist.
    - The file extension is not a supported video format.
    - The video file is corrupted and cannot be decoded.
    - cv2.VideoCapture fails to open the file.
    - A seek operation targets a frame number out of range.

    Example
    -------
        raise VideoSourceError("File 'clip.avi' could not be opened by OpenCV.")
    """


# ---------------------------------------------------------------------------
# Image source exceptions
# ---------------------------------------------------------------------------

class ImageSourceError(CameraModuleError):
    """
    Raised for errors related to static image file sources.

    Typical causes
    --------------
    - The specified file path does not exist.
    - The file extension is not a supported image format.
    - cv2.imread() returns None (unreadable or corrupt file).
    - No image has been loaded before get_image() is called.

    Example
    -------
        raise ImageSourceError("File 'photo.xyz' has an unsupported extension.")
    """


# ---------------------------------------------------------------------------
# Frame acquisition exceptions
# ---------------------------------------------------------------------------

class FrameAcquisitionError(CameraModuleError):
    """
    Raised when a frame received by FrameManager fails validation.

    Typical causes
    --------------
    - The frame is None.
    - The NumPy array has zero dimensions or an unexpected shape.
    - The frame dtype is not uint8 (unexpected pixel format).
    - No frame has been stored when ``get_frame()`` is called.

    Example
    -------
        raise FrameAcquisitionError("Received frame is None — source may be exhausted.")
    """
