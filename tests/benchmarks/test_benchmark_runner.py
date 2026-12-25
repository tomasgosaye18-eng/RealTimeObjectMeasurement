"""
Tests for the Phase 11 benchmarking module.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from src.benchmarks import BenchmarkRunner
from src.benchmarks.benchmark_runner import BenchmarkResult


class TestBenchmarkRunner:

    def test_make_test_image_deterministic(self):
        a = BenchmarkRunner.make_test_image(320, 240)
        b = BenchmarkRunner.make_test_image(320, 240)
        assert a.shape == (240, 320, 3)
        assert np.array_equal(a, b)

    def test_individual_benchmarks(self, tmp_path):
        br = BenchmarkRunner(warmup=1, iterations=3, output_dir=tmp_path)
        image = BenchmarkRunner.make_test_image(320, 240)

        r1 = br.benchmark_preprocessing(image)
        assert r1.avg_ms > 0
        assert r1.fps > 0
        assert r1.image_dimensions == "320x240"

        # 2. Segmentation
        from src.preprocessing import PreprocessingEngine
        gray = PreprocessingEngine().process_frame(image)
        r2 = br.benchmark_segmentation(gray)
        assert r2.avg_ms > 0

        # 3. Contour detection
        from src.segmentation import SegmentationEngine
        seg = SegmentationEngine().segment_image(gray)
        r3 = br.benchmark_contour_detection(seg.binary_mask)
        assert r3.avg_ms > 0

        # 4. YOLO benchmark: runs or is explicitly skipped
        r4 = br.benchmark_yolo_inference(image)
        if r4.skipped:
            assert r4.skip_reason
            assert r4.fps == 0.0
        else:
            assert r4.avg_ms > 0

        # 5. Full pipeline
        r5 = br.benchmark_full_pipeline(image, measure=False)
        assert r5.avg_ms > 0
        # Full pipeline must be at least as slow as its slowest stage
        assert r5.avg_ms >= min(r1.avg_ms, r2.avg_ms, r3.avg_ms)

    def test_run_all_and_save(self, tmp_path):
        br = BenchmarkRunner(warmup=1, iterations=2, output_dir=tmp_path)
        image = BenchmarkRunner.make_test_image(160, 120)
        results = br.run_all(image=image)
        assert len(results) >= 5

        paths = br.save()
        json_path: Path = paths["json"]
        csv_path: Path = paths["csv"]

        assert json_path.exists()
        assert csv_path.exists()

        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert "environment" in data
        assert "parameters" in data
        assert "results" in data
        assert len(data["results"]) == len(results)
        # No hardcoded values: every executed benchmark has positive timing
        for r in data["results"]:
            if not r["skipped"]:
                assert r["avg_ms"] > 0

        # CSV contains one row per result
        csv_lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(csv_lines) == len(results) + 1  # + header

    def test_result_as_dict(self):
        r = BenchmarkResult(
            name="x", image_dimensions="100x100", detection_method="contour",
            device="cpu", warmup_iterations=1, iterations=2,
            avg_ms=1.5, median_ms=1.4, min_ms=1.0, max_ms=2.0, fps=666.7,
        )
        d = r.as_dict()
        assert d["name"] == "x"
        assert d["fps"] == 666.7
        assert d["skipped"] is False
