"""
yolo.yolo_detector
------------------
Main YOLO detection engine.

``YOLODetector`` coordinates model loading, device selection, class
filtering, and result parsing into a simple ``detect(image)`` interface.
It is the primary entry point for single-image YOLO inference.

The detector:
- Loads the model on first call (lazy initialization).
- Validates the input image before inference.
- Runs inference via ``YOLOModel.predict()``.
- Parses raw Ultralytics results into ``YOLODetection`` / ``YOLOResult``.
- Applies class filtering after parsing.
- Returns structured ``YOLOResult`` objects.
- Never modifies the input image.
- Never contains GUI or visualization logic.

Usage
-----
    from pathlib import Path
    import numpy as np
    from src.yolo import YOLODetector, YOLOConfig

    cfg = YOLOConfig(
        model_path=Path("models/yolov8n.pt"),
        confidence_threshold=0.5,
        allowed_classes=["person", "car"],
    )
    detector = YOLODetector(cfg)

    image = cv2.imread("photo.jpg")
    result = detector.detect(image)

    for det in result.detections:
        print(f"{det.class_name}: {det.confidence:.2f} @ "
              f"({det.x},{det.y},{det.width},{det.height})")
"""

from __future__ import annotations

import time
import logging
from typing import Optional

import numpy as np

from src.yolo.yolo_config import YOLOConfig
from src.yolo.yolo_result import YOLODetection, YOLOResult
from src.yolo.model_loader import ModelLoader
from src.yolo.yolo_model import YOLOModel
from src.yolo.class_filter import ClassFilter
from src.yolo.device_manager import DeviceManager
from src.yolo.exceptions import InferenceError, InvalidInputError, ModelLoadError
from src.utils.logger import get_logger

logger = get_logger(__name__)


class YOLODetector:
    """
    Main YOLO detection engine for single-image inference.

    Parameters
    ----------
    config : YOLOConfig, optional
        YOLO configuration.  If not provided, default YOLOConfig is used.

    Attributes
    ----------
    config : YOLOConfig
        Active configuration.

    Notes
    -----
    The model is loaded lazily on the first call to ``detect()``.
    Call ``initialize()`` explicitly to pre-load the model and surface
    any loading errors early.
    """

    def __init__(self, config: Optional[YOLOConfig] = None) -> None:
        self.config = config if config is not None else YOLOConfig()
        self._loader: ModelLoader = ModelLoader(self.config)
        self._model: Optional[YOLOModel] = None
        self._class_filter: Optional[ClassFilter] = None
        self._device: Optional[str] = None

        # Performance tracking
        self._images_processed: int = 0
        self._total_inference_ms: float = 0.0
        self._last_inference_ms: float = 0.0

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """
        Pre-load the model and resolve the inference device.

        This method is called automatically on the first ``detect()``
        call.  Call it explicitly to surface loading errors before
        processing begins.

        Raises
        ------
        ModelLoadError
            When the model file is missing or cannot be loaded.
        DeviceError
            When the requested device is unavailable and fallback is off.
        """
        if self._model is not None:
            return

        # Resolve device
        dm = DeviceManager(allow_fallback=True)
        self._device = dm.resolve_device(self.config.device)
        logger.info("YOLODetector: resolved device → '%s'", self._device)

        # Update config device to resolved value so YOLOModel uses it
        self.config.device = self._device

        # Load model
        raw_model = self._loader.load()
        self._model = YOLOModel(raw_model, self.config)

        # Initialize class filter with model's vocabulary
        self._class_filter = ClassFilter(self.config, self._model.class_names)

        logger.info(
            "YOLODetector initialized: model='%s', classes=%d, filter=%r",
            self._model.model_name,
            self._model.num_classes,
            self._class_filter,
        )

    def is_initialized(self) -> bool:
        """Return True when the model is loaded and ready."""
        return self._model is not None

    def release(self) -> None:
        """
        Release the loaded model and free memory (Phase 11).

        After ``release()`` the detector returns to its uninitialized
        state; calling ``initialize()`` again reloads the model.
        Safe to call when no model is loaded.
        """
        try:
            if self._loader is not None:
                self._loader.unload()
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("ModelLoader unload failed: %s", e)
        self._model = None
        self._class_filter = None
        logger.debug("YOLODetector released")

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_image(image: np.ndarray) -> None:
        """
        Validate the input image before inference.

        Parameters
        ----------
        image : np.ndarray
            Input image to validate.

        Raises
        ------
        InvalidInputError
            When the image is None, not an ndarray, has zero size, wrong
            number of dimensions, or unsupported dtype.
        """
        if image is None:
            raise InvalidInputError("Input image is None.")

        if not isinstance(image, np.ndarray):
            raise InvalidInputError(
                f"Input must be a NumPy ndarray; got {type(image).__name__}."
            )

        if image.size == 0:
            raise InvalidInputError("Input image is empty (zero size).")

        if image.ndim not in (2, 3):
            raise InvalidInputError(
                f"Input image must be 2-D (grayscale) or 3-D (BGR/RGB); "
                f"got {image.ndim}-D array."
            )

        if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
            raise InvalidInputError(
                f"Input image must have 1, 3, or 4 channels; "
                f"got {image.shape[2]} channels."
            )

        if image.dtype != np.uint8:
            raise InvalidInputError(
                f"Input image must have dtype uint8; got {image.dtype}. "
                "Convert with:  image.astype(np.uint8)"
            )

    # ------------------------------------------------------------------
    # Result parsing
    # ------------------------------------------------------------------

    def _parse_results(self, raw_results, image_shape) -> list:
        """
        Convert Ultralytics Results into a list of YOLODetection objects.

        Parameters
        ----------
        raw_results : list[ultralytics.engine.results.Results]
            Raw output from ``YOLOModel.predict()``.
        image_shape : tuple[int, int]
            (height, width) of the input image.

        Returns
        -------
        list[YOLODetection]
            Parsed detections, with sequential object IDs starting at 0.
        """
        detections = []
        object_id = 0

        # raw_results is a list; for single-image inference it has one element
        for result in raw_results:
            if result.boxes is None or len(result.boxes) == 0:
                continue

            boxes = result.boxes
            for i in range(len(boxes)):
                try:
                    # Bounding box in xyxy format
                    xyxy = boxes.xyxy[i].cpu().numpy()
                    x1, y1, x2, y2 = (
                        int(xyxy[0]), int(xyxy[1]),
                        int(xyxy[2]), int(xyxy[3]),
                    )

                    # Clamp to image boundaries
                    h, w = image_shape
                    x1 = max(0, min(x1, w - 1))
                    y1 = max(0, min(y1, h - 1))
                    x2 = max(0, min(x2, w))
                    y2 = max(0, min(y2, h))

                    bbox_w = x2 - x1
                    bbox_h = y2 - y1

                    if bbox_w <= 0 or bbox_h <= 0:
                        continue

                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    cls_name = self._model.get_class_name(cls_id)

                    detection = YOLODetection(
                        object_id=object_id,
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        x=x1,
                        y=y1,
                        width=bbox_w,
                        height=bbox_h,
                    )
                    detections.append(detection)
                    object_id += 1

                except Exception as exc:
                    logger.warning("Skipping malformed detection box %d: %s", i, exc)
                    continue

        return detections

    # ------------------------------------------------------------------
    # Main inference
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray) -> YOLOResult:
        """
        Run YOLO inference on a single image.

        Parameters
        ----------
        image : np.ndarray
            BGR uint8 image (OpenCV format), shape (H, W, 3) or (H, W).
            The original image is never modified.

        Returns
        -------
        YOLOResult
            Structured detection result.  ``success`` is False and
            ``message`` describes the error when inference fails without
            raising (e.g. empty detections are not an error).

        Raises
        ------
        InvalidInputError
            When the input image fails validation.
        ModelLoadError
            When the model cannot be loaded on first call.
        InferenceError
            When Ultralytics raises during inference.
        """
        t_start = time.perf_counter()

        # Validate input before attempting inference
        self._validate_image(image)

        # Lazy initialization
        if not self.is_initialized():
            self.initialize()

        h, w = image.shape[:2]
        image_shape = (h, w)
        model_name = self._model.model_name

        t_inference_start = time.perf_counter()
        try:
            raw_results = self._model.predict(image)
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(
                f"Unexpected error during YOLO inference: {exc}"
            ) from exc
        t_inference_end = time.perf_counter()
        inference_ms = (t_inference_end - t_inference_start) * 1000.0

        # Parse raw results into YOLODetection objects
        try:
            all_detections = self._parse_results(raw_results, image_shape)
        except Exception as exc:
            raise InferenceError(
                f"Failed to parse YOLO results: {exc}"
            ) from exc

        # Apply class filter
        filtered = self._class_filter.filter_detections(all_detections)

        # Re-assign sequential object IDs after filtering
        for new_id, det in enumerate(filtered):
            det.object_id = new_id

        t_end = time.perf_counter()
        total_ms = (t_end - t_start) * 1000.0

        # Update performance counters
        self._images_processed += 1
        self._total_inference_ms += inference_ms
        self._last_inference_ms = inference_ms

        result = YOLOResult(
            detections=filtered,
            detection_count=len(filtered),
            model_name=model_name,
            inference_device=self._device or "unknown",
            inference_time_ms=inference_ms,
            total_time_ms=total_ms,
            image_shape=image_shape,
            success=True,
            message=(
                f"{len(filtered)} object(s) detected"
                if filtered
                else "No objects detected"
            ),
        )

        logger.debug(
            "YOLODetector: %d detection(s) in %.2fms [model='%s', device='%s']",
            len(filtered),
            inference_ms,
            model_name,
            self._device,
        )
        return result

    # ------------------------------------------------------------------
    # Performance / info
    # ------------------------------------------------------------------

    def get_detector_info(self) -> dict:
        """
        Return a summary of this detector and its performance statistics.

        Returns
        -------
        dict
            Keys: ``is_initialized``, ``model_name``, ``device``,
            ``images_processed``, ``average_inference_ms``,
            ``last_inference_ms``.
        """
        avg_ms = (
            self._total_inference_ms / self._images_processed
            if self._images_processed > 0
            else 0.0
        )
        return {
            "is_initialized": self.is_initialized(),
            "model_name": self._model.model_name if self._model else None,
            "device": self._device,
            "images_processed": self._images_processed,
            "average_inference_ms": round(avg_ms, 2),
            "last_inference_ms": round(self._last_inference_ms, 2),
        }

    def reset_stats(self) -> None:
        """Reset inference performance counters."""
        self._images_processed = 0
        self._total_inference_ms = 0.0
        self._last_inference_ms = 0.0

    def __repr__(self) -> str:
        return (
            f"YOLODetector("
            f"initialized={self.is_initialized()}, "
            f"device='{self._device or self.config.device}', "
            f"conf={self.config.confidence_threshold})"
        )
