"""
yolo.model_loader
-----------------
Loads and validates a pretrained YOLO model from a file path.

Responsibilities
----------------
- Validate that the model file exists before attempting to load it.
- Initialize the Ultralytics YOLO model safely.
- Handle corrupted, incompatible, or missing weight files with clear
  error messages.
- Expose basic model metadata after loading.
- Avoid loading the same model repeatedly via an optional cache.
- Never download weights automatically unless ``allow_download=True``
  is explicitly set in YOLOConfig.

Usage
-----
    from pathlib import Path
    from src.yolo import ModelLoader, YOLOConfig

    cfg = YOLOConfig(model_path=Path("models/yolov8n.pt"))
    loader = ModelLoader(cfg)
    model = loader.load()          # returns a loaded Ultralytics YOLO

    info = loader.get_model_info()
    print(info["model_name"])
    print(info["class_names"])
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from src.yolo.exceptions import ModelLoadError
from src.yolo.yolo_config import YOLOConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Ultralytics is an optional dependency — imported lazily at load time
# so the rest of the application continues to work even when ultralytics
# is not yet installed.


class ModelLoader:
    """
    Loads and validates a YOLO model from a configured file path.

    Parameters
    ----------
    config : YOLOConfig
        YOLO configuration supplying ``model_path``, ``allow_download``,
        and ``verbose``.

    Attributes
    ----------
    config : YOLOConfig
        The configuration this loader was constructed with.

    Notes
    -----
    The loader caches the loaded model internally.  Calling ``load()``
    a second time with the same path returns the cached instance without
    re-reading the file.  Call ``unload()`` to release the cached model
    and free memory.
    """

    def __init__(self, config: YOLOConfig) -> None:
        self.config = config
        self._model: Optional[Any] = None          # cached Ultralytics YOLO
        self._loaded_path: Optional[Path] = None   # path of cached model

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _import_ultralytics() -> Any:
        """
        Import and return the Ultralytics YOLO class.

        Raises
        ------
        ModelLoadError
            When ultralytics is not installed.
        """
        try:
            from ultralytics import YOLO  # type: ignore
            return YOLO
        except ImportError as exc:
            raise ModelLoadError(
                "The 'ultralytics' package is required for YOLO inference "
                "but is not installed.\n"
                "Install it with:  pip install ultralytics>=8.1.0\n"
                f"Original error: {exc}"
            ) from exc

    def _validate_path(self, path: Path) -> None:
        """
        Confirm the model file exists and is a regular file.

        Parameters
        ----------
        path : Path
            Absolute or relative path to the model weights file.

        Raises
        ------
        ModelLoadError
            When the file does not exist, is a directory, or the
            path is not a supported weight format.
        """
        if not path.exists():
            raise ModelLoadError(
                f"Model file not found: '{path}'\n"
                "Provide a valid path to a YOLO weights file (e.g. yolov8n.pt).\n"
                "To use a pretrained model, download it from:\n"
                "  https://github.com/ultralytics/assets/releases\n"
                "and place it in the 'models/' directory.\n"
                "Alternatively, set allow_download=True in YOLOConfig to let "
                "Ultralytics download the weights automatically."
            )

        if path.is_dir():
            raise ModelLoadError(
                f"Expected a model file but found a directory: '{path}'"
            )

        supported = {".pt", ".pth", ".onnx", ".tflite", ".engine", ".yaml"}
        if path.suffix.lower() not in supported:
            raise ModelLoadError(
                f"Unsupported model file extension '{path.suffix}' for '{path}'.\n"
                f"Supported formats: {', '.join(sorted(supported))}"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> Any:
        """
        Load the YOLO model specified in ``config.model_path``.

        Returns the same cached instance on repeated calls without
        re-reading the file.

        Returns
        -------
        ultralytics.YOLO
            The loaded model, ready for inference.

        Raises
        ------
        ModelLoadError
            - ``ultralytics`` is not installed.
            - Model file is missing or has an unsupported extension.
            - Ultralytics raises during model construction (corrupt file,
              incompatible architecture, etc.).
        """
        path = self.config.model_path

        # Return cached model when path matches
        if self._model is not None and self._loaded_path == path:
            logger.debug("Returning cached YOLO model: '%s'", path.name)
            return self._model

        # When downloading is not allowed, the file must already exist
        if not self.config.allow_download:
            self._validate_path(path)

        YOLO = self._import_ultralytics()

        logger.info("Loading YOLO model from '%s' …", path)
        try:
            # Ultralytics handles download internally when allow_download is
            # True and the path is a known model name (e.g. "yolov8n.pt").
            # When allow_download is False and the file is absent,
            # _validate_path() has already raised above.
            model = YOLO(str(path), verbose=self.config.verbose)
        except Exception as exc:
            raise ModelLoadError(
                f"Ultralytics failed to load model '{path}'.\n"
                f"Reason: {exc}\n"
                "Ensure the file is a valid, non-corrupted YOLO weights file."
            ) from exc

        self._model = model
        self._loaded_path = path
        logger.info(
            "YOLO model loaded successfully: '%s'",
            self._get_model_name(model, path),
        )
        return model

    def unload(self) -> None:
        """
        Release the cached model and free memory.

        After calling ``unload()``, the next call to ``load()`` will
        re-read the model file from disk.
        """
        if self._model is not None:
            logger.debug("Unloading YOLO model: '%s'", self._loaded_path)
            self._model = None
            self._loaded_path = None

    def is_loaded(self) -> bool:
        """Return True when a model is currently cached."""
        return self._model is not None

    def get_model_info(self) -> Dict[str, object]:
        """
        Return metadata about the currently loaded model.

        Returns
        -------
        dict
            Keys:
            - ``model_name`` (str): Stem of the weight file name.
            - ``model_path`` (str): Full path as a string.
            - ``is_loaded`` (bool): Whether a model is cached.
            - ``class_names`` (dict[int, str] or None): Class mapping from
              the model's ``names`` attribute when available.
            - ``task`` (str or None): Model task (e.g., "detect").
            - ``num_classes`` (int or None): Number of output classes.

        Notes
        -----
        Returns ``None`` values for model-specific fields when no model
        is loaded or when the metadata attribute is not available.
        """
        path = self.config.model_path
        info: Dict[str, object] = {
            "model_name": path.stem,
            "model_path": str(path),
            "is_loaded": self._model is not None,
            "class_names": None,
            "task": None,
            "num_classes": None,
        }

        if self._model is not None:
            try:
                names = self._model.names  # dict[int, str]
                info["class_names"] = names
                info["num_classes"] = len(names)
            except AttributeError:
                pass

            try:
                info["task"] = self._model.task
            except AttributeError:
                pass

        return info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_model_name(model: Any, path: Path) -> str:
        """Return a human-readable model name from the loaded object."""
        try:
            return model.info(detailed=False) or path.stem  # type: ignore
        except Exception:
            return path.stem

    def __repr__(self) -> str:
        return (
            f"ModelLoader("
            f"path='{self.config.model_path.name}', "
            f"loaded={self.is_loaded()})"
        )
