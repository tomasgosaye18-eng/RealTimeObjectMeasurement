"""
yolo.inference_engine
---------------------
High-level inference coordinator supporting image, video, and webcam sources.

``InferenceEngine`` wraps ``YOLODetector`` and integrates it with the
Phase 2 camera acquisition modules (``CameraManager``, ``VideoSource``,
``ImageSource``).  It provides consistent interfaces for running YOLO
detection on:
- Static images (single-frame)
- Recorded video files (frame-by-frame)
- Live webcam streams (continuous)

The engine never creates duplicate camera acquisition systems — it reuses
the existing Phase 2 modules.

Usage
-----
    from pathlib import Path
    from src.yolo import InferenceEngine, YOLOConfig

    cfg = YOLOConfig(model_path=Path("models/yolov8n.pt"))
    engine = InferenceEngine(cfg)

    # Image inference
    result = engine.infer_image("photo.jpg")

    # Video inference (generator)
    for frame_num, result, frame in engine.infer_video("clip.mp4"):
        print(f"Frame {frame_num}: {result.detection_count} detections")

    # Webcam inference (generator, runs until interrupted)
    for frame_num, result, frame in engine.infer_webcam(camera_index=0):
        print(f"Frame {frame_num}: {result.detection_count} detections")
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

from src.yolo.yolo_config import YOLOConfig
from src.yolo.yolo_detector import YOLODetector
from src.yolo.yolo_result import YOLOResult
from src.yolo.exceptions import YOLOError, InvalidInputError

# Phase 2 camera acquisition imports
from src.camera import CameraManager, VideoSource, ImageSource
from src.camera import CameraModuleError

from src.utils.logger import get_logger

logger = get_logger(__name__)


class InferenceEngine:
    """
    Coordinator for running YOLO inference across multiple acquisition sources.

    Parameters
    ----------
    config : YOLOConfig, optional
        YOLO configuration.  If not provided, defaults are used.

    Attributes
    ----------
    config : YOLOConfig
        Active YOLO configuration.
    detector : YOLODetector
        The underlying YOLO detector instance.
    """

    def __init__(self, config: Optional[YOLOConfig] = None) -> None:
        self.config = config if config is not None else YOLOConfig()
        self.detector = YOLODetector(self.config)

        logger.debug("InferenceEngine initialized.")

    # ------------------------------------------------------------------
    # Image inference (single-frame)
    # ------------------------------------------------------------------

    def infer_image(
        self,
        image_path: str | Path,
    ) -> YOLOResult:
        """
        Run YOLO inference on a single static image file.

        Parameters
        ----------
        image_path : str or Path
            Path to the image file.

        Returns
        -------
        YOLOResult
            Detection result.

        Raises
        ------
        InvalidInputError
            When the image file cannot be loaded or is invalid.
        YOLOError
            When inference fails.
        """
        logger.info("Running YOLO inference on image: '%s'", image_path)

        try:
            source = ImageSource()
            source.load_image(str(image_path))
            image = source.get_image()
        except Exception as exc:
            raise InvalidInputError(
                f"Failed to load image '{image_path}': {exc}"
            ) from exc

        if image is None:
            raise InvalidInputError(f"Image loaded from '{image_path}' is None.")

        result = self.detector.detect(image)
        logger.info(
            "Image inference complete: %d detection(s) in %.2fms.",
            result.detection_count,
            result.inference_time_ms,
        )
        return result

    def infer_image_array(
        self,
        image: np.ndarray,
    ) -> YOLOResult:
        """
        Run YOLO inference on an in-memory image array.

        Parameters
        ----------
        image : np.ndarray
            BGR uint8 image (OpenCV format).

        Returns
        -------
        YOLOResult
            Detection result.

        Raises
        ------
        InvalidInputError
            When the image array is invalid.
        YOLOError
            When inference fails.
        """
        return self.detector.detect(image)

    # ------------------------------------------------------------------
    # Video inference (frame-by-frame generator)
    # ------------------------------------------------------------------

    def infer_video(
        self,
        video_path: str | Path,
        max_frames: Optional[int] = None,
    ) -> Generator[Tuple[int, YOLOResult, np.ndarray], None, None]:
        """
        Run YOLO inference on a recorded video file, frame by frame.

        Yields results as a generator.  The caller controls the loop and
        can break early.

        Parameters
        ----------
        video_path : str or Path
            Path to the video file.
        max_frames : int, optional
            Stop after processing this many frames.  ``None`` means process
            the entire video.

        Yields
        ------
        (frame_number, result, frame)
            - ``frame_number`` (int): Zero-based frame index.
            - ``result`` (YOLOResult): Detection result for this frame.
            - ``frame`` (np.ndarray): The original BGR frame.

        Raises
        ------
        YOLOError
            When the video file cannot be opened or inference fails.
        """
        logger.info("Starting YOLO inference on video: '%s'", video_path)

        source = VideoSource()
        try:
            source.open_video(str(video_path))
        except CameraModuleError as exc:
            raise YOLOError(
                f"Cannot open video file '{video_path}': {exc}"
            ) from exc

        frame_num = 0
        processed = 0

        try:
            while True:
                frame = source.read_frame()
                if frame is None:
                    logger.info("Reached end of video at frame %d.", frame_num)
                    break

                try:
                    result = self.detector.detect(frame)
                    yield (frame_num, result, frame)
                except YOLOError as exc:
                    logger.warning(
                        "Inference failed on frame %d: %s. Skipping.",
                        frame_num, exc,
                    )
                    # Yield an empty result rather than breaking
                    result = YOLOResult(
                        success=False,
                        message=f"Inference failed: {exc}",
                        image_shape=(frame.shape[0], frame.shape[1]),
                    )
                    yield (frame_num, result, frame)

                frame_num += 1
                processed += 1

                if max_frames is not None and processed >= max_frames:
                    logger.info(
                        "Reached max_frames limit (%d). Stopping.",
                        max_frames,
                    )
                    break

        finally:
            source.release()
            logger.info(
                "Video inference complete: %d frames processed.", processed
            )

    # ------------------------------------------------------------------
    # Webcam inference (continuous generator)
    # ------------------------------------------------------------------

    def infer_webcam(
        self,
        camera_index: int = 0,
        max_frames: Optional[int] = None,
    ) -> Generator[Tuple[int, YOLOResult, np.ndarray], None, None]:
        """
        Run YOLO inference on a live webcam stream, frame by frame.

        Yields results as a generator.  The caller controls the loop and
        should break when done (e.g., on user input or after a fixed count).

        Parameters
        ----------
        camera_index : int, optional
            OS camera device index (default: 0).
        max_frames : int, optional
            Stop after processing this many frames.  ``None`` means run
            indefinitely (until the caller breaks).

        Yields
        ------
        (frame_number, result, frame)
            - ``frame_number`` (int): Sequential frame counter.
            - ``result`` (YOLOResult): Detection result for this frame.
            - ``frame`` (np.ndarray): The original BGR frame.

        Raises
        ------
        YOLOError
            When the camera cannot be opened or critical errors occur.

        Notes
        -----
        The generator runs indefinitely when ``max_frames`` is None.
        The caller must break the loop explicitly (e.g., on ``'q'`` key).
        """
        logger.info(
            "Starting YOLO inference on webcam (index=%d).", camera_index
        )

        manager = CameraManager(camera_index=camera_index)
        try:
            manager.open_camera()
        except CameraModuleError as exc:
            raise YOLOError(
                f"Cannot open camera index {camera_index}: {exc}"
            ) from exc

        frame_num = 0
        processed = 0

        try:
            while manager.is_opened():
                frame = manager.read_frame()
                if frame is None:
                    logger.warning(
                        "Failed to read frame %d from webcam. Continuing.",
                        frame_num,
                    )
                    continue

                try:
                    result = self.detector.detect(frame)
                    yield (frame_num, result, frame)
                except YOLOError as exc:
                    logger.warning(
                        "Inference failed on frame %d: %s. Skipping.",
                        frame_num, exc,
                    )
                    result = YOLOResult(
                        success=False,
                        message=f"Inference failed: {exc}",
                        image_shape=(frame.shape[0], frame.shape[1]),
                    )
                    yield (frame_num, result, frame)

                frame_num += 1
                processed += 1

                if max_frames is not None and processed >= max_frames:
                    logger.info(
                        "Reached max_frames limit (%d). Stopping.",
                        max_frames,
                    )
                    break

        finally:
            manager.release()
            logger.info(
                "Webcam inference complete: %d frames processed.", processed
            )

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def get_engine_info(self) -> dict:
        """
        Return metadata about this engine and its detector.

        Returns
        -------
        dict
            Keys: ``config``, ``detector_info``.
        """
        return {
            "config": self.config.as_dict(),
            "detector_info": self.detector.get_detector_info(),
        }

    def __repr__(self) -> str:
        return (
            f"InferenceEngine("
            f"model='{self.config.model_path.name}', "
            f"conf={self.config.confidence_threshold}, "
            f"device='{self.config.device}')"
        )
