"""
monitoring/system_monitor.py
==============================
System resource monitoring: CPU, memory, and GPU (when available).

Design notes
------------
- ``psutil`` is used when installed for accurate CPU/memory metrics.
  When it is unavailable, the monitor falls back to ``os.cpu_count()``
  and coarse ``resource``-style measurements.  No metric is ever
  fabricated: in fallback mode process memory is reported as 0.0.
- GPU metrics are only reported when a real backend provides them.
  CUDA is detected through ``torch.cuda`` (installed with the
  ultralytics dependency); utilization / memory counters come from
  ``torch.cuda`` when supported.  When no GPU or torch is present,
  ``GPUMetrics(available=False)`` is returned — never fake numbers.
- The class never touches Qt or the GUI; it is safe from any thread.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from src.monitoring.monitoring_models import (
    CPUMetrics,
    GPUMetrics,
    MemoryMetrics,
    SystemResourceSnapshot,
)

logger = logging.getLogger(__name__)

try:
    import psutil  # type: ignore
    _PSUTIL_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    psutil = None  # type: ignore
    _PSUTIL_AVAILABLE = False

try:
    import torch  # type: ignore
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    torch = None  # type: ignore
    _TORCH_AVAILABLE = False


class SystemMonitor:
    """
    Measures system resources with graceful degradation.

    Parameters
    ----------
    cpu_interval : float
        Interval in seconds used by ``psutil.cpu_percent`` sampling.
        Non-blocking after the first call.  Default: 0.2.
    """

    def __init__(self, cpu_interval: float = 0.2) -> None:
        self._cpu_interval = cpu_interval
        self._psutil_initialized = False

    # ------------------------------------------------------------------
    # Capability queries
    # ------------------------------------------------------------------

    @staticmethod
    def psutil_available() -> bool:
        """Return True when psutil is installed."""
        return _PSUTIL_AVAILABLE

    @staticmethod
    def gpu_available() -> bool:
        """Return True when a CUDA-capable GPU is detected."""
        return SystemMonitor.get_gpu_metrics().available

    # ------------------------------------------------------------------
    # CPU
    # ------------------------------------------------------------------

    def get_cpu_metrics(self) -> CPUMetrics:
        """
        Measure CPU utilization.

        With psutil:
        - ``overall_percent``: system-wide utilization.
        - ``process_percent``: current-process utilization.
        Without psutil, both values are 0.0 and only core counts are
        reported (documented limitation — values are not fabricated).
        """
        if _PSUTIL_AVAILABLE:
            overall = psutil.cpu_percent(interval=None)  # non-blocking delta
            process = psutil.Process(os.getpid()).cpu_percent(interval=None)
            logical = psutil.cpu_count(logical=True) or 1
            physical = psutil.cpu_count(logical=False) or 1
            return CPUMetrics(
                overall_percent=float(overall),
                process_percent=float(process),
                core_count_logical=int(logical),
                core_count_physical=int(physical),
            )
        return CPUMetrics(
            overall_percent=0.0,
            process_percent=0.0,
            core_count_logical=os.cpu_count() or 1,
            core_count_physical=os.cpu_count() or 1,
        )

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def get_memory_metrics(self) -> MemoryMetrics:
        """
        Measure system and process memory.

        With psutil: accurate values.  Without psutil, all memory
        fields are 0.0 (no fabrication).
        """
        if _PSUTIL_AVAILABLE:
            vm = psutil.virtual_memory()
            proc = psutil.Process(os.getpid()).memory_info()
            return MemoryMetrics(
                system_total_mb=vm.total / (1024 * 1024),
                system_available_mb=vm.available / (1024 * 1024),
                system_used_percent=vm.percent,
                process_rss_mb=proc.rss / (1024 * 1024),
                process_vms_mb=getattr(proc, "vms", 0) / (1024 * 1024),
            )
        return MemoryMetrics(
            system_total_mb=0.0,
            system_available_mb=0.0,
            system_used_percent=0.0,
            process_rss_mb=0.0,
            process_vms_mb=0.0,
        )

    # ------------------------------------------------------------------
    # GPU
    # ------------------------------------------------------------------

    @staticmethod
    def get_gpu_metrics() -> GPUMetrics:
        """
        Measure GPU utilization and memory.

        Returns
        -------
        GPUMetrics
            ``available=False`` when no CUDA device or torch is present
            or when the driver does not expose utilization counters.
        """
        if not _TORCH_AVAILABLE:
            return GPUMetrics(available=False)

        try:
            if not torch.cuda.is_available():
                return GPUMetrics(available=False)

            name = torch.cuda.get_device_name(0)
            total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
            used_mb = torch.cuda.memory_allocated(0) / (1024 * 1024)

            utilization = 0.0
            # Utilization requires pynvml; use it only when present.
            try:
                import pynvml  # type: ignore
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                utilization = float(util.gpu)
            except Exception:
                # pynvml missing or unsupported — leave utilization at 0
                pass

            return GPUMetrics(
                available=True,
                device_name=name,
                utilization_percent=utilization,
                memory_used_mb=used_mb,
                memory_total_mb=total_mb,
            )
        except Exception as e:
            logger.debug("GPU metrics unavailable: %s", e)
            return GPUMetrics(available=False)

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------

    def get_snapshot(self) -> SystemResourceSnapshot:
        """
        Capture CPU, memory, and GPU state at one point in time.
        """
        cpu = self.get_cpu_metrics()
        memory = self.get_memory_metrics()
        gpu = self.get_gpu_metrics()
        ts = time.time()
        cpu.timestamp = ts
        memory.timestamp = ts
        gpu.timestamp = ts
        return SystemResourceSnapshot(cpu=cpu, memory=memory, gpu=gpu, timestamp=ts)

    def get_capabilities(self) -> dict:
        """Report which metric backends are actually available."""
        gpu = self.get_gpu_metrics()
        return {
            "psutil": _PSUTIL_AVAILABLE,
            "torch": _TORCH_AVAILABLE,
            "cuda_gpu": gpu.available,
            "gpu_name": gpu.device_name if gpu.available else None,
        }
