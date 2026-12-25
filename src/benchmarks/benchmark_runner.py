"""
benchmarks/benchmark_runner.py
================================
Performance benchmarking module (Phase 11).

Benchmarks (all measured with real wall-clock timing, warm-up runs
first, results never hardcoded):

- Image preprocessing
- Segmentation
- Contour detection
- YOLO inference (skipped when the model/ultralytics is unavailable)
- Measurement
- Full pipeline execution

Each benchmark records:
    input image dimensions, detection method, hardware/device,
    warm-up iterations, measured iterations, and
    avg / median / min / max execution time; FPS where meaningful.

Outputs JSON and CSV files under results/benchmarks/.

Comparison rules (per the Phase 11 brief):
- Contour and YOLO are only compared under clearly described
  conditions (same input, same machine, cold model excluded).
- Their confidence values are NOT treated as equivalent.
- No accuracy claims are made — only timing.
"""

from __future__ import annotations

import csv
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    """Result of one benchmarked operation."""

    name: str
    image_dimensions: str            # "WxH"
    detection_method: str           # contour | yolo | pipeline
    device: str                      # CPU / GPU name / n.a.
    warmup_iterations: int
    iterations: int
    avg_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    fps: float
    skipped: bool = False
    skip_reason: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "image_dimensions": self.image_dimensions,
            "detection_method": self.detection_method,
            "device": self.device,
            "warmup_iterations": self.warmup_iterations,
            "iterations": self.iterations,
            "avg_ms": round(self.avg_ms, 3),
            "median_ms": round(self.median_ms, 3),
            "min_ms": round(self.min_ms, 3),
            "max_ms": round(self.max_ms, 3),
            "fps": round(self.fps, 2),
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "timestamp": self.timestamp,
        }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class BenchmarkRunner:
    """
    Repeatably benchmarks the CV pipeline stages.

    Parameters
    ----------
    warmup : int
        Warm-up iterations excluded from the statistics.
    iterations : int
        Measured iterations per benchmark.
    output_dir : Path, optional
        Directory for JSON / CSV output.  Defaults to
        ``results/benchmarks``.
    """

    def __init__(
        self,
        warmup: int = 3,
        iterations: int = 20,
        output_dir: Optional[Path] = None,
    ) -> None:
        self._warmup = max(1, warmup)
        self._iterations = max(1, iterations)
        if output_dir is None:
            from config.settings import settings
            output_dir = settings.BENCHMARK_RESULTS_DIR
        self._output_dir = Path(output_dir)
        self._results: List[BenchmarkResult] = []
        self._env_info = self._collect_environment()

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_environment() -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cores": str(__import__('os').cpu_count()),
        }
        try:
            import cv2
            info["opencv"] = cv2.__version__
        except ImportError:
            info["opencv"] = "unavailable"
        try:
            import psutil
            info["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
        except ImportError:
            info["ram_gb"] = None
        try:
            import torch
            if torch.cuda.is_available():
                info["cuda_gpu"] = torch.cuda.get_device_name(0)
            else:
                info["cuda_gpu"] = None
        except ImportError:
            info["cuda_gpu"] = None
        return info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dims(image: np.ndarray) -> str:
        h, w = image.shape[:2]
        return f"{w}x{h}"

    def _time_op(self, fn, *args, **kwargs) -> List[float]:
        """Run *fn* for warm-up + measured iterations; return measured ms."""
        for _ in range(self._warmup):
            fn(*args, **kwargs)
        timings = []
        for _ in range(self._iterations):
            t0 = time.perf_counter()
            fn(*args, **kwargs)
            timings.append((time.perf_counter() - t0) * 1000.0)
        return timings

    def _record(
        self,
        name: str,
        timings: List[float],
        image: np.ndarray,
        method: str,
        device: str,
    ) -> BenchmarkResult:
        result = BenchmarkResult(
            name=name,
            image_dimensions=self._dims(image),
            detection_method=method,
            device=device,
            warmup_iterations=self._warmup,
            iterations=self._iterations,
            avg_ms=statistics.mean(timings),
            median_ms=statistics.median(timings),
            min_ms=min(timings),
            max_ms=max(timings),
            fps=1000.0 / statistics.mean(timings) if statistics.mean(timings) > 0 else 0.0,
        )
        self._results.append(result)
        logger.info(
            "Benchmark %-24s avg=%7.2f ms  median=%7.2f ms  fps=%5.1f",
            name, result.avg_ms, result.median_ms, result.fps,
        )
        return result

    def _skipped(self, name: str, reason: str, image: np.ndarray,
                 method: str) -> BenchmarkResult:
        result = BenchmarkResult(
            name=name,
            image_dimensions=self._dims(image),
            detection_method=method,
            device="n/a",
            warmup_iterations=self._warmup,
            iterations=0,
            avg_ms=0.0, median_ms=0.0, min_ms=0.0, max_ms=0.0, fps=0.0,
            skipped=True,
            skip_reason=reason,
        )
        self._results.append(result)
        return result

    # ------------------------------------------------------------------
    # Test image
    # ------------------------------------------------------------------

    @staticmethod
    def make_test_image(width: int = 640, height: int = 480) -> np.ndarray:
        """Deterministic synthetic scene: bright rectangle on dark background."""
        import cv2
        rng = np.random.default_rng(42)
        img = rng.integers(0, 30, (height, width, 3), dtype=np.uint8)
        cv2.rectangle(img, (width // 4, height // 4),
                      (3 * width // 4, 3 * height // 4), (210, 210, 210), -1)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        return img

    # ------------------------------------------------------------------
    # Individual benchmarks
    # ------------------------------------------------------------------

    def benchmark_preprocessing(self, image: np.ndarray) -> BenchmarkResult:
        from src.preprocessing import PreprocessingEngine
        engine = PreprocessingEngine()
        timings = self._time_op(engine.process_frame, image)
        return self._record("preprocessing", timings, image, "contour", self._env_info["processor"])

    def benchmark_segmentation(self, gray: np.ndarray) -> BenchmarkResult:
        from src.segmentation import SegmentationEngine
        engine = SegmentationEngine()
        timings = self._time_op(engine.segment_image, gray)
        return self._record("segmentation", timings, gray, "contour", self._env_info["processor"])

    def benchmark_contour_detection(self, mask: np.ndarray) -> BenchmarkResult:
        from src.detection import ContourDetector
        detector = ContourDetector()
        timings = self._time_op(detector.detect, mask)
        return self._record("contour_detection", timings, mask, "contour", self._env_info["processor"])

    def benchmark_measurement(self, det_result, profile) -> BenchmarkResult:
        from src.measurement import MeasurementEngine
        engine = MeasurementEngine()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        timings = self._time_op(engine.measure, det_result, profile)
        return self._record("measurement", timings, image, "contour", self._env_info["processor"])

    def benchmark_yolo_inference(self, image: np.ndarray) -> BenchmarkResult:
        try:
            from config.settings import settings
            from src.yolo import YOLODetector, DeviceManager

            if not Path(settings.YOLO_MODEL_PATH).exists():
                return self._skipped(
                    "yolo_inference",
                    "YOLO weights not found", image, "yolo",
                )

            detector = YOLODetector()
            detector.initialize()
            try:
                device = DeviceManager().get_best_device()
                timings = self._time_op(detector.detect, image)
                return self._record("yolo_inference", timings, image, "yolo", device)
            finally:
                detector.release()
        except ImportError:
            return self._skipped(
                "yolo_inference", "ultralytics not installed", image, "yolo"
            )
        except Exception as e:
            return self._skipped("yolo_inference", str(e), image, "yolo")

    def benchmark_full_pipeline(self, image: np.ndarray,
                                 measure: bool = False) -> BenchmarkResult:
        from src.monitoring.pipeline_monitor import PipelineMonitor
        from src.calibration import CalibrationEngine

        profile = None
        if measure:
            profile = CalibrationEngine().calibrate_scale(
                known_length=10.0, pixel_length=100.0, unit="cm",
                name="benchmark-full-pipeline",
            )

        pm = PipelineMonitor()

        def run():
            pm.run_full_pipeline(
                image,
                calibration_profile=profile,
                detection_method="contour",
                measure=measure,
            )

        timings = self._time_op(run)
        return self._record("full_pipeline", timings, image, "contour", self._env_info["processor"])

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def run_all(self, image: Optional[np.ndarray] = None,
                include_yolo: bool = True) -> List[BenchmarkResult]:
        """
        Run every benchmark and return all results.
        """
        from src.preprocessing import PreprocessingEngine
        from src.segmentation import SegmentationEngine
        from src.detection import ContourDetector
        from src.calibration import CalibrationEngine

        image = image if image is not None else self.make_test_image()

        logger.info("=== Phase 11 benchmark run (warmup=%d, iterations=%d) ===",
                    self._warmup, self._iterations)
        logger.info("Environment: %s", json.dumps(self._env_info))

        # Stage-by-stage
        self.benchmark_preprocessing(image)

        gray = PreprocessingEngine().process_frame(image)
        self.benchmark_segmentation(gray)

        seg = SegmentationEngine().segment_image(gray)
        self.benchmark_contour_detection(seg.binary_mask)

        det = ContourDetector().detect(seg.binary_mask)
        profile = CalibrationEngine().calibrate_scale(
            known_length=10.0, pixel_length=100.0, unit="cm", name="benchmark"
        )
        if det.has_objects():
            self.benchmark_measurement(det, profile)

        if include_yolo:
            self.benchmark_yolo_inference(image)

        self.benchmark_full_pipeline(image, measure=True)

        logger.info("=== benchmark run complete: %d results ===", len(self._results))
        return self._results

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    @property
    def results(self) -> List[BenchmarkResult]:
        return list(self._results)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "environment": self._env_info,
            "parameters": {
                "warmup_iterations": self._warmup,
                "iterations": self._iterations,
            },
            "notes": (
                "Contour and YOLO timings are comparable only under the "
                "identical input, machine, and conditions recorded here. "
                "Detection confidence values are NOT equivalent between "
                "methods, and no accuracy claim is made by this benchmark — "
                "timing only."
            ),
            "results": [r.as_dict() for r in self._results],
        }

    def save(self) -> Dict[str, Path]:
        """
        Write results as JSON and CSV into the output directory.

        Returns
        -------
        dict with 'json' and 'csv' paths.
        """
        self._output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        json_path = self._output_dir / f"benchmark_{stamp}.json"
        json_path.write_text(
            json.dumps(self.to_dict(), indent=2), encoding="utf-8"
        )

        csv_path = self._output_dir / f"benchmark_{stamp}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(BenchmarkResult(
                name="", image_dimensions="", detection_method="",
                device="", warmup_iterations=0, iterations=0,
                avg_ms=0, median_ms=0, min_ms=0, max_ms=0, fps=0,
            ).as_dict().keys()))
            writer.writeheader()
            for r in self._results:
                writer.writerow(r.as_dict())

        logger.info("Benchmarks saved: %s, %s", json_path, csv_path)
        return {"json": json_path, "csv": csv_path}
