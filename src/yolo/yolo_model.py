"""
yolo.yolo_model
---------------
Framework abstraction wrapper around a loaded YOLO model.

This wrapper separates the Ultralytics-specific API from the rest of
the application.  All other YOLO modules interact with ``YOLOModel``
rather than with Ultralytics objects directly, so the underlying
framework can be replaced in future phases without touching unrelated
code.

Responsibilities
----------------
- Hold a reference to the loaded model.
- Expose model metadata (class names, task, name).
- Provide a single ``predict()`` method for running inference.
- Handle inference errors and re-raise as ``InferenceError``.
- Never contain GUI, visualization, or measurement logic.

Usage
-----
    from pathlib import Path
    from src.yolo import YOLOConfig, ModelLoader, YOLOModel

    cfg = YOLOConfig(model_path=Path("models/yolov8n.pt"))
    loader = ModelLoader(cfg)
    raw_model = loader.load()

    model = YOLOModel(raw_model, config=cfg)
    raw_results = model.predict(image)   # list of Ultralytics Results

    print(model.class_names)             # {0: 'person', 1: 'bicycle', ...}
    print(model.model_name)              # "yolov8n"
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.yolo.exceptions import InferenceError, ModelLoadError
from src.yolo.yolo_config import YOLOConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class YOLOModel:
    """
    Framework-agnostic wrapper around a loaded Ultralytics YOLO model.

    Parameters
    ----------
    model : ultralytics.YOLO
        A fully loaded Ultralytics YOLO instance (returned by
        ``ModelLoader.load()``).
    config : YOLOConfig
        YOLO configuration supplying inference hyperparameters.

    Attributes
    ----------
    config : YOLOConfig
        Configuration used for inference.

    Notes
    -----
    This class does not load the model itself — that is ``ModelLoader``'s
    responsibility.  ``YOLOModel`` receives an already-loaded instance
    and wraps it.

    ``predict()`` returns the raw Ultralytics ``Results`` list.  The
    ``YOLODetector`` is responsible for converting those results into
    ``YOLODetection`` / ``YOLOResult`` objects.
    """

    def __init__(self, model: Any, config: YOLOConfig) -> None:
        if model is None:
            raise ModelLoadError(
                "Cannot create YOLOModel: model must not be None. "
                "Use ModelLoader.load() to obtain a valid model first."
            )
        self._model = model
        self.config = config

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @property
    def class_names(self) -> Dict[int, str]:
        """
        Dict mapping class ID → class name from the model.

        Returns an empty dict when the attribute is unavailable.
        """
        try:
            names = self._model.names
            return dict(names) if names else {}
        except AttributeError:
            logger.warning("Model does not expose a 'names' attribute.")
            return {}

    @property
    def num_classes(self) -> int:
        """Number of output classes in the model."""
        return len(self.class_names)

    @property
    def model_name(self) -> str:
        """
        Stem of the model weights file name (e.g. ``"yolov8n"``).

        Falls back to ``"unknown"`` when the path cannot be determined.
        """
        try:
            # Ultralytics stores the original path as model.model_name or
            # indirectly via the ckpt_path attribute
            path_attr = getattr(self._model, "ckpt_path", None)
            if path_attr:
                return Path(str(path_attr)).stem
        except Exception:
            pass
        # Fall back to config path
        return self.config.model_path.stem

    @property
    def task(self) -> Optional[str]:
        """
        Model task type (e.g. ``"detect"``, ``"segment"``).

        Returns ``None`` when the attribute is unavailable.
        """
        try:
            return self._model.task  # type: ignore
        except AttributeError:
            return None

    def get_class_name(self, class_id: int) -> str:
        """
        Return the class name for a given ID.

        Parameters
        ----------
        class_id : int
            Numeric class ID.

        Returns
        -------
        str
            The class name, or ``f"class_{class_id}"`` as a safe
            fallback when the ID is not in the model's vocabulary.
        """
        return self.class_names.get(class_id, f"class_{class_id}")

    def get_model_info(self) -> Dict[str, object]:
        """
        Return a metadata dictionary describing this model.

        Returns
        -------
        dict
            Keys: ``model_name``, ``task``, ``num_classes``,
            ``class_names``, ``device``.
        """
        return {
            "model_name": self.model_name,
            "task": self.task,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "device": self.config.device,
        }

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(
        self,
        image: np.ndarray,
        device: Optional[str] = None,
    ) -> List[Any]:
        """
        Run YOLO inference on a single image.

        Parameters
        ----------
        image : np.ndarray
            BGR uint8 image (OpenCV format), shape (H, W, 3) or (H, W).
        device : str, optional
            Override the device for this call.  When ``None``, the device
            from ``config.device`` is used.

        Returns
        -------
        list
            Ultralytics ``Results`` list (one element per input image).
            Pass this to ``YOLODetector._parse_results()`` to convert
            to ``YOLODetection`` objects.

        Raises
        ------
        InferenceError
            When Ultralytics raises during inference, with the original
            exception attached as the cause.
        """
        infer_device = device if device is not None else self.config.device

        try:
            results = self._model.predict(
                source=image,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                imgsz=self.config.imgsz,
                device=infer_device,
                max_det=self.config.max_detections,
                half=self.config.half_precision,
                verbose=self.config.verbose,
                stream=False,  # return all results at once, not a generator
            )
        except Exception as exc:
            raise InferenceError(
                f"YOLO inference failed on device '{infer_device}': {exc}\n"
                "Check that the input image is a valid BGR uint8 NumPy array "
                "and that the model is compatible with the requested device."
            ) from exc

        return results

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"YOLOModel("
            f"name='{self.model_name}', "
            f"task='{self.task}', "
            f"classes={self.num_classes}, "
            f"device='{self.config.device}')"
        )
