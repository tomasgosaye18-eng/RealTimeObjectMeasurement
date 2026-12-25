"""
src/camera/preview.py
=====================
Development-only OpenCV preview utilities for Phase 2 manual verification.

This module provides three standalone preview functions:

* :func:`run_camera_preview`  — live webcam feed.
* :func:`run_video_preview`   — recorded video file playback.
* :func:`run_image_preview`   — static image display.

None of these functions belong in the production pipeline.  They exist
solely to let developers verify that the acquisition layer works correctly
before the PySide6 GUI is built in Phase 9.

Keyboard controls (all modes)
------------------------------
* ``Q`` or ``ESC`` — quit / close the preview window.
* ``S``            — save the current frame to ``results/images/``.
* ``P``            — pause / resume (video preview only).

Usage
-----
    from src.camera.preview import run_camera_preview, run_video_preview, run_image_preview

    run_camera_preview(camera_index=0)
    run_video_preview("clip.mp4")
    run_image_preview("photo.jpg")
"""

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.camera.camera_config import CameraConfig
from src.camera.camera_manager import CameraManager
from src.camera.exceptions import CameraInitializationError, CameraModuleError
from src.camera.frame_manager import FrameManager
from src.camera.image_source import ImageSource
from src.camera.video_source import VideoSource
from src.utils.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Directory where saved frames are written
_SAVE_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "images"


def _save_frame(frame: np.ndarray, prefix: str = "frame") -> Path:
    """
    Save *frame* as a PNG file in the results/images directory.

    Parameters
    ----------
    frame : numpy.ndarray
        BGR frame to save.
    prefix : str
        Filename prefix (default ``"frame"``).

    Returns
    -------
    Path
        Absolute path of the written file.
    """
    _SAVE_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = _SAVE_DIR / f"{prefix}_{timestamp}.png"
    cv2.imwrite(str(filename), frame)
    logger.info("Frame saved: '%s'", filename)
    return filename


def _overlay_text(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """
    Render informational text lines onto a copy of *frame*.

    Parameters
    ----------
    frame : numpy.ndarray
        Source BGR frame.
    lines : list[str]
        Text lines drawn from the top-left corner downward.

    Returns
    -------
    numpy.ndarray
        New array with text overlaid (original is not modified).
    """
    display = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness, colour = 0.55, 1, (0, 255, 0)
    shadow_colour = (0, 0, 0)
    x, y_start, line_height = 10, 24, 22

    for i, line in enumerate(lines):
        y = y_start + i * line_height
        # Shadow for readability on any background
        cv2.putText(display, line, (x + 1, y + 1), font, scale,
                    shadow_colour, thickness + 1, cv2.LINE_AA)
        cv2.putText(display, line, (x, y), font, scale,
                    colour, thickness, cv2.LINE_AA)
    return display


# ---------------------------------------------------------------------------
# Public preview functions
# ---------------------------------------------------------------------------

def run_camera_preview(
    camera_index: int = CameraConfig.DEFAULT_CAMERA_INDEX,
    width: int = CameraConfig.DEFAULT_CAMERA_WIDTH,
    height: int = CameraConfig.DEFAULT_CAMERA_HEIGHT,
) -> None:
    """
    Open a live webcam preview in an OpenCV window.

    The preview loop runs until the user presses **Q**, **ESC**, or closes
    the window.  Pressing **S** saves the current frame to
    ``results/images/``.

    Parameters
    ----------
    camera_index : int
        OS camera index (default 0).
    width : int
        Requested capture width (default 1280).
    height : int
        Requested capture height (default 720).

    Raises
    ------
    CameraInitializationError
        When the requested camera device is unavailable.
    """
    logger.info("Starting webcam preview (index=%d).", camera_index)

    fm = FrameManager()

    try:
        with CameraManager(camera_index, width, height) as cam:
            info = cam.get_camera_info()
            logger.info("Camera info: %s", info)
            print(
                f"\n  [Camera Preview]  {info['width']}x{info['height']} "
                f"@ {info['fps']:.1f} FPS\n"
                f"  Controls: Q/ESC = quit | S = save frame\n"
            )

            window = CameraConfig.PREVIEW_WINDOW_NAME
            cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

            while cam.is_opened():
                frame = cam.read_frame()
                if frame is None:
                    continue

                fm.update(frame)
                meta = fm.get_metadata()

                overlay_lines = [
                    f"Camera {camera_index}  {meta['width']}x{meta['height']}",
                    f"Frame #{meta['frame_index']}",
                    "Q/ESC: quit   S: save",
                ]
                display = _overlay_text(frame, overlay_lines)
                cv2.imshow(window, display)

                key = cv2.waitKey(CameraConfig.PREVIEW_WAIT_MS) & 0xFF
                if key in (CameraConfig.KEY_QUIT, CameraConfig.KEY_ESC):
                    logger.info("Webcam preview stopped by user.")
                    break
                if key == CameraConfig.KEY_SAVE:
                    _save_frame(frame, prefix="webcam")
                    print(f"  Frame #{meta['frame_index']} saved.")

                # Exit if the window was closed via the OS close button
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break

    except CameraInitializationError as exc:
        logger.error("Could not open webcam: %s", exc)
        print(f"\n  [ERROR] {exc}\n")
        raise
    finally:
        cv2.destroyAllWindows()
        logger.info("Webcam preview ended. Total frames captured: %d.", fm.get_frame_index())


def run_video_preview(file_path: str | Path) -> None:
    """
    Play a recorded video file in an OpenCV preview window.

    The preview runs frame-by-frame at the video's native FPS.  Pressing
    **P** toggles pause/resume; **Q** or **ESC** stops playback; **S**
    saves the current frame.

    Parameters
    ----------
    file_path : str or Path
        Path to the video file.

    Raises
    ------
    VideoSourceError
        When the file cannot be opened.
    """
    logger.info("Starting video preview: '%s'.", file_path)

    fm = FrameManager()
    source = VideoSource()

    try:
        source.open_video(file_path)
        info = source.get_video_info()
        fps = info["fps"]
        wait_ms = max(1, int(1000.0 / fps))

        print(
            f"\n  [Video Preview]  {info['filename']}\n"
            f"  {info['width']}x{info['height']} | {fps:.2f} FPS | "
            f"{info['total_frames']} frames | {info['duration_seconds']:.1f}s\n"
            f"  Controls: Q/ESC = quit | S = save frame | P = pause/resume\n"
        )

        window = CameraConfig.PREVIEW_WINDOW_NAME
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

        paused = False

        while True:
            if not paused:
                frame = source.read_frame()
                if frame is None:
                    logger.info("Video playback reached end of file.")
                    print("  [End of video]")
                    # Hold the last frame until the user closes
                    if fm.has_frame():
                        paused = True
                    else:
                        break

            if fm.has_frame() or frame is not None:
                if not paused and frame is not None:
                    fm.update(frame)

                meta = fm.get_metadata()
                current_pos = source.get_current_position() if not paused else info["total_frames"]
                status = "PAUSED" if paused else "PLAYING"

                overlay_lines = [
                    f"{info['filename']}",
                    f"{meta['width']}x{meta['height']} | {fps:.1f} FPS",
                    f"Frame {current_pos}/{info['total_frames']}  [{status}]",
                    "Q/ESC: quit   S: save   P: pause/resume",
                ]
                display = _overlay_text(fm.get_frame(), overlay_lines)
                cv2.imshow(window, display)

            key = cv2.waitKey(wait_ms if not paused else 30) & 0xFF
            if key in (CameraConfig.KEY_QUIT, CameraConfig.KEY_ESC):
                logger.info("Video preview stopped by user.")
                break
            if key == CameraConfig.KEY_SAVE and fm.has_frame():
                _save_frame(fm.get_frame(), prefix="video")
                print(f"  Frame saved.")
            if key == CameraConfig.KEY_PAUSE:
                paused = not paused
                logger.info("Video %s.", "paused" if paused else "resumed")
                print(f"  {'Paused.' if paused else 'Resumed.'}")

            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    except CameraModuleError as exc:
        logger.error("Video preview error: %s", exc)
        print(f"\n  [ERROR] {exc}\n")
        raise
    finally:
        source.release()
        cv2.destroyAllWindows()
        logger.info("Video preview ended.")


def run_image_preview(file_path: str | Path) -> None:
    """
    Display a static image in an OpenCV preview window.

    The window stays open until the user presses any key or closes it.
    Pressing **S** saves a copy of the image to ``results/images/``.

    Parameters
    ----------
    file_path : str or Path
        Path to the image file.

    Raises
    ------
    ImageSourceError
        When the file cannot be loaded.
    """
    logger.info("Starting image preview: '%s'.", file_path)

    source = ImageSource()

    try:
        source.load_image(file_path)
        info = source.get_image_info()

        print(
            f"\n  [Image Preview]  {info['filename']}\n"
            f"  {info['width']}x{info['height']} | {info['channels']} channel(s) | "
            f"{info['file_size_bytes']:,} bytes\n"
            f"  Controls: Q/ESC = quit | S = save copy\n"
        )

        image = source.get_image()
        window = CameraConfig.PREVIEW_WINDOW_NAME
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

        overlay_lines = [
            f"{info['filename']}",
            f"{info['width']}x{info['height']}  {info['channels']}ch  {info['dtype']}",
            "Q/ESC: quit   S: save copy",
        ]
        display = _overlay_text(image, overlay_lines)
        cv2.imshow(window, display)

        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (CameraConfig.KEY_QUIT, CameraConfig.KEY_ESC):
                logger.info("Image preview closed by user.")
                break
            if key == CameraConfig.KEY_SAVE:
                _save_frame(image, prefix="image")
                print("  Image copy saved.")

            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

    except CameraModuleError as exc:
        logger.error("Image preview error: %s", exc)
        print(f"\n  [ERROR] {exc}\n")
        raise
    finally:
        source.release()
        cv2.destroyAllWindows()
        logger.info("Image preview ended.")
