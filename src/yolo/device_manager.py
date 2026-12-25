"""
yolo.device_manager
-------------------
Device selection and availability checking for YOLO inference.

Supports CPU, CUDA (NVIDIA GPU), and MPS (Apple Silicon) inference.
When a specific device is requested but unavailable, the manager either
falls back to CPU (if ``allow_fallback=True``) or raises ``DeviceError``.

CUDA is never assumed to be present — availability is checked at runtime
via ``torch.cuda.is_available()``.

Usage
-----
    from src.yolo import DeviceManager

    manager = DeviceManager()

    # Detect best available device
    device = manager.resolve_device("auto")   # "cuda" if available, else "cpu"

    # Check availability without committing
    info = manager.get_device_info()
    print(info["cuda_available"])   # True / False

    # Explicit CPU (always works)
    device = manager.resolve_device("cpu")
"""

from __future__ import annotations

import logging
from typing import Dict

from src.yolo.exceptions import DeviceError
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DeviceManager:
    """
    Detects and resolves the best available inference device.

    Attributes
    ----------
    allow_fallback : bool
        When True (default), falling back from CUDA/MPS to CPU when the
        requested device is unavailable is allowed and logged as a warning.
        When False, an unavailable device raises ``DeviceError``.

    Notes
    -----
    PyTorch is an optional dependency (required for CUDA/MPS detection and
    Ultralytics inference).  When PyTorch is not installed the manager
    still works, but always reports CUDA and MPS as unavailable and
    resolves any ``"auto"`` request to ``"cpu"``.
    """

    def __init__(self, allow_fallback: bool = True) -> None:
        self.allow_fallback = allow_fallback
        self._torch_available: bool = self._check_torch()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_torch() -> bool:
        """Return True when torch can be imported."""
        try:
            import torch  # noqa: F401
            return True
        except ImportError:
            return False

    def _cuda_available(self) -> bool:
        """Return True when CUDA is available via PyTorch."""
        if not self._torch_available:
            return False
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def _mps_available(self) -> bool:
        """Return True when Apple MPS is available via PyTorch."""
        if not self._torch_available:
            return False
        try:
            import torch
            return (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
        except Exception:
            return False

    def _cuda_device_count(self) -> int:
        """Return the number of CUDA devices (0 when CUDA is unavailable)."""
        if not self._cuda_available():
            return 0
        try:
            import torch
            return torch.cuda.device_count()
        except Exception:
            return 0

    def _cuda_device_name(self, index: int = 0) -> str:
        """Return the CUDA device name, or empty string on failure."""
        try:
            import torch
            return torch.cuda.get_device_name(index)
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def resolve_device(self, requested: str) -> str:
        """
        Resolve the requested device string to a concrete device.

        Parameters
        ----------
        requested : str
            One of ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"mps"``.

        Returns
        -------
        str
            Concrete device: ``"cpu"``, ``"cuda"``, or ``"mps"``.
            Ultralytics also accepts ``"cuda:0"`` etc., but this method
            returns the base name; callers may append ``":0"`` if needed.

        Raises
        ------
        DeviceError
            When the requested device is unavailable and
            ``allow_fallback`` is False.
        """
        requested = requested.lower().strip()

        if requested == "cpu":
            logger.debug("Device selected: cpu")
            return "cpu"

        if requested == "auto":
            return self._auto_select()

        if requested == "cuda":
            return self._select_cuda()

        if requested == "mps":
            return self._select_mps()

        raise DeviceError(
            f"Unknown device '{requested}'. Valid options: "
            "'auto', 'cpu', 'cuda', 'mps'."
        )

    def _auto_select(self) -> str:
        """Select the best device automatically."""
        if self._cuda_available():
            logger.info("Auto device selection: CUDA available — using GPU.")
            return "cuda"
        if self._mps_available():
            logger.info("Auto device selection: MPS available — using Apple Silicon GPU.")
            return "mps"
        logger.info("Auto device selection: no GPU detected — using CPU.")
        return "cpu"

    def _select_cuda(self) -> str:
        """Return 'cuda' or fall back to CPU."""
        if self._cuda_available():
            logger.info(
                "CUDA device selected: %s",
                self._cuda_device_name() or "CUDA GPU",
            )
            return "cuda"
        # GPU not available
        msg = (
            "CUDA was requested for inference but torch.cuda.is_available() "
            "returned False.  "
            "Ensure CUDA-enabled PyTorch is installed and a compatible GPU is "
            "present.  "
            "Install with:  pip install torch torchvision --index-url "
            "https://download.pytorch.org/whl/cu121"
        )
        if self.allow_fallback:
            logger.warning("%s  Falling back to CPU.", msg)
            return "cpu"
        raise DeviceError(msg)

    def _select_mps(self) -> str:
        """Return 'mps' or fall back to CPU."""
        if self._mps_available():
            logger.info("MPS device selected (Apple Silicon).")
            return "mps"
        msg = (
            "MPS was requested for inference but torch.backends.mps.is_available() "
            "returned False.  "
            "MPS requires macOS 12.3+ and an Apple Silicon chip (M1/M2/M3)."
        )
        if self.allow_fallback:
            logger.warning("%s  Falling back to CPU.", msg)
            return "cpu"
        raise DeviceError(msg)

    def get_device_info(self) -> Dict[str, object]:
        """
        Return a dictionary describing the available compute devices.

        Returns
        -------
        dict
            Keys:
            - ``torch_available`` (bool): PyTorch is importable.
            - ``cuda_available`` (bool): CUDA is available.
            - ``cuda_device_count`` (int): Number of CUDA devices.
            - ``cuda_device_names`` (list[str]): Names of CUDA devices.
            - ``mps_available`` (bool): MPS is available.
            - ``recommended_device`` (str): Best device via auto selection.
        """
        cuda_count = self._cuda_device_count()
        cuda_names = [
            self._cuda_device_name(i) for i in range(cuda_count)
        ]
        return {
            "torch_available": self._torch_available,
            "cuda_available": self._cuda_available(),
            "cuda_device_count": cuda_count,
            "cuda_device_names": cuda_names,
            "mps_available": self._mps_available(),
            "recommended_device": self._auto_select(),
        }

    def is_device_available(self, device: str) -> bool:
        """
        Return True when the requested device is available.

        Parameters
        ----------
        device : str
            One of ``"cpu"``, ``"cuda"``, ``"mps"``.

        Returns
        -------
        bool
        """
        device = device.lower().strip()
        if device == "cpu":
            return True
        if device == "cuda":
            return self._cuda_available()
        if device == "mps":
            return self._mps_available()
        return False

    def __repr__(self) -> str:
        info = self.get_device_info()
        return (
            f"DeviceManager("
            f"torch={info['torch_available']}, "
            f"cuda={info['cuda_available']}, "
            f"mps={info['mps_available']}, "
            f"recommended='{info['recommended_device']}')"
        )
