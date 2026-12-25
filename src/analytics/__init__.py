"""
analytics
---------
Phase 10 — Measurement analytics and statistical insight engine.

This package computes statistical summaries over stored measurement
sessions. All calculations use actual database records — no fabricated
or estimated values.

Public API
----------
AnalyticsEngine
    Main entry point for all analytics operations.
StatisticsCalculator
    Per-unit statistical computations.
AnalyticsSummary, SessionActivity, DimensionStats, MethodDistribution
    Structured result models for the GUI.

Usage
-----
    from src.analytics import AnalyticsEngine
    from src.database import DatabaseManager

    db = DatabaseManager()
    db.initialize()

    engine = AnalyticsEngine(db)
    summary = engine.get_full_summary()

    print(summary.total_sessions)
    print(summary.total_objects)
    print(summary.dimension_stats)
"""

from src.analytics.analytics_engine import AnalyticsEngine
from src.analytics.statistics_calculator import StatisticsCalculator
from src.analytics.analytics_models import (
    AnalyticsSummary,
    SessionActivity,
    DimensionStats,
    MethodDistribution,
)

__all__ = [
    "AnalyticsEngine",
    "StatisticsCalculator",
    "AnalyticsSummary",
    "SessionActivity",
    "DimensionStats",
    "MethodDistribution",
]
