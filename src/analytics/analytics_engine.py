"""
analytics.analytics_engine
--------------------------
Main entry point for all analytics operations.

AnalyticsEngine coordinates statistical computations, session activity
tracking, and aggregated summaries over the entire measurement database.
"""

import logging
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, Optional

from sqlalchemy import func

from src.analytics.analytics_models import (
    AnalyticsSummary,
    DimensionStats,
    MethodDistribution,
    SessionActivity,
)
from src.analytics.statistics_calculator import StatisticsCalculator
from src.database.database_manager import DatabaseManager
from src.database.models import (
    DetectionRecord,
    MeasurementSession,
    ObjectMeasurement,
)

logger = logging.getLogger(__name__)


class AnalyticsEngine:
    """
    Compute analytics and statistical summaries over stored measurement data.
    
    All calculations use actual database records. No data is fabricated
    or estimated.
    
    Parameters
    ----------
    db_manager : DatabaseManager
        Initialized database manager.
    
    Example
    -------
    >>> from src.database import DatabaseManager
    >>> from src.analytics import AnalyticsEngine
    >>> 
    >>> db = DatabaseManager()
    >>> db.initialize()
    >>> 
    >>> engine = AnalyticsEngine(db)
    >>> summary = engine.get_full_summary()
    >>> print(summary.total_sessions, summary.success_rate)
    """

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager

    def get_full_summary(
        self,
        preferred_unit: Optional[str] = None,
    ) -> AnalyticsSummary:
        """
        Compute a complete analytics summary.
        
        Parameters
        ----------
        preferred_unit : str, optional
            If provided, compute overall dimension statistics using this unit.
            If None, uses the unit with the most measurements.
        
        Returns
        -------
        AnalyticsSummary
            Comprehensive summary of all measurement data.
        """
        try:
            with self.db_manager.session_scope() as db_session:
                calculator = StatisticsCalculator(db_session)

                # 1. Session counts
                total_sessions = db_session.query(MeasurementSession).count()

                # 2. Object counts
                total_objects = (
                    db_session
                    .query(func.sum(MeasurementSession.total_objects))
                    .scalar() or 0
                )

                # 3. Measurement counts
                counts = calculator.compute_total_counts()

                # 4. Dimension statistics
                stats_by_unit = calculator.compute_by_unit()
                overall_stats = calculator.compute_overall(preferred_unit)

                # 5. Method distribution
                method_dist = self._compute_method_distribution(db_session)

                # 6. Session activity
                activity = self._compute_recent_activity(db_session)

                # 7. Calibration counts
                cal_counts = self._compute_calibration_counts(db_session)

                # 8. Class distribution (YOLO only)
                class_dist = self._compute_class_distribution(db_session)

                # Build summary
                summary = AnalyticsSummary(
                    total_sessions=total_sessions,
                    total_objects=int(total_objects),
                    total_measurements=counts["total"],
                    successful_measurements=counts["successful"],
                    failed_measurements=counts["failed"],
                    dimension_stats=overall_stats,
                    dimension_stats_by_unit=stats_by_unit,
                    method_distribution=method_dist,
                    recent_activity=activity,
                    calibrated_sessions=cal_counts["calibrated"],
                    uncalibrated_sessions=cal_counts["uncalibrated"],
                    class_distribution=class_dist,
                )

                logger.debug("Computed full analytics summary: %s", summary)
                return summary

        except Exception as e:
            logger.error("Failed to compute analytics summary: %s", e)
            # Return empty summary rather than raising
            return AnalyticsSummary()

    def get_dimension_stats_by_unit(self) -> Dict[str, DimensionStats]:
        """
        Return dimension statistics grouped by measurement unit.
        
        Returns
        -------
        dict[str, DimensionStats]
            Keyed by length_unit.
        """
        try:
            with self.db_manager.session_scope() as db_session:
                calculator = StatisticsCalculator(db_session)
                return calculator.compute_by_unit()
        except Exception as e:
            logger.error("Failed to compute dimension stats: %s", e)
            return {}

    def get_method_distribution(self) -> MethodDistribution:
        """
        Return detection method distribution.
        
        Returns
        -------
        MethodDistribution
        """
        try:
            with self.db_manager.session_scope() as db_session:
                return self._compute_method_distribution(db_session)
        except Exception as e:
            logger.error("Failed to compute method distribution: %s", e)
            return MethodDistribution()

    def get_recent_activity(
        self,
        days: int = 30,
        period: str = "daily",
    ) -> SessionActivity:
        """
        Return session activity over the last N days.
        
        Parameters
        ----------
        days : int
            Number of days to look back.
        period : str
            'daily' | 'weekly' | 'monthly'
        
        Returns
        -------
        SessionActivity
        """
        try:
            with self.db_manager.session_scope() as db_session:
                return self._compute_recent_activity(db_session, days, period)
        except Exception as e:
            logger.error("Failed to compute activity: %s", e)
            return SessionActivity(period=period)

    def get_class_distribution(self) -> Dict[str, int]:
        """
        Return count of detections per object class (YOLO only).
        
        Returns
        -------
        dict
            {class_name: count}
        """
        try:
            with self.db_manager.session_scope() as db_session:
                return self._compute_class_distribution(db_session)
        except Exception as e:
            logger.error("Failed to compute class distribution: %s", e)
            return {}

    # ------------------------------------------------------------------
    # Private compute methods
    # ------------------------------------------------------------------

    def _compute_method_distribution(
        self, db_session
    ) -> MethodDistribution:
        """Compute detection method distribution."""
        rows = (
            db_session
            .query(
                MeasurementSession.detection_method,
                func.count(MeasurementSession.id),
            )
            .group_by(MeasurementSession.detection_method)
            .all()
        )

        method_counts = {method: count for method, count in rows}
        total = sum(method_counts.values())

        return MethodDistribution(
            method_counts=method_counts,
            total_sessions=total,
        )

    def _compute_recent_activity(
        self,
        db_session,
        days: int = 30,
        period: str = "daily",
    ) -> SessionActivity:
        """
        Compute session activity over the last N days.
        
        Groups sessions by day, week, or month.
        """
        cutoff = datetime.utcnow() - timedelta(days=days)

        sessions = (
            db_session
            .query(MeasurementSession)
            .filter(MeasurementSession.created_at >= cutoff)
            .order_by(MeasurementSession.created_at)
            .all()
        )

        # Aggregate by period
        counts: Dict[datetime, int] = defaultdict(int)

        for session in sessions:
            ts = session.created_at
            if period == "daily":
                key = datetime(ts.year, ts.month, ts.day)
            elif period == "weekly":
                # First day of the week
                week_start = ts - timedelta(days=ts.weekday())
                key = datetime(week_start.year, week_start.month, week_start.day)
            elif period == "monthly":
                key = datetime(ts.year, ts.month, 1)
            else:
                key = datetime(ts.year, ts.month, ts.day)

            counts[key] += 1

        # Convert to sorted list of tuples
        activity_data = sorted(counts.items())

        return SessionActivity(
            period=period,
            activity_data=activity_data,
        )

    def _compute_calibration_counts(self, db_session) -> Dict[str, int]:
        """Return count of calibrated vs uncalibrated sessions."""
        calibrated = (
            db_session
            .query(func.count(MeasurementSession.id))
            .filter(MeasurementSession.calibration_id.isnot(None))
            .scalar() or 0
        )

        uncalibrated = (
            db_session
            .query(func.count(MeasurementSession.id))
            .filter(MeasurementSession.calibration_id.is_(None))
            .scalar() or 0
        )

        return {
            "calibrated": calibrated,
            "uncalibrated": uncalibrated,
        }

    def _compute_class_distribution(self, db_session) -> Dict[str, int]:
        """Return count of detections per class (YOLO only)."""
        rows = (
            db_session
            .query(
                DetectionRecord.class_name,
                func.count(DetectionRecord.id),
            )
            .filter(DetectionRecord.class_name.isnot(None))
            .group_by(DetectionRecord.class_name)
            .all()
        )

        return {class_name: count for class_name, count in rows}
