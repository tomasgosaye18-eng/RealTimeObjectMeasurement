"""
src.benchmarks
===============
Phase 11 — performance benchmarking.

Public API
----------
BenchmarkRunner
    Repeatably measures each pipeline stage and writes structured
    results to CSV / JSON.
"""

from src.benchmarks.benchmark_runner import BenchmarkRunner, BenchmarkResult

__all__ = ["BenchmarkRunner", "BenchmarkResult"]
