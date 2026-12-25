"""
analytics.analytics_models
--------------------------
Data models for analytics results.

These dataclasses provide structured, strongly-typed analytics results
suitable for GUI display and further processing.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class DimensionStats:
    """
    Statistical summary for object dimensions.
    
    All statistics are computed from successful measurements with
    compatible units. Missing or incompatible measurements are excluded.
    
    Attributes
    ----------
    unit : str
        The measurement unit (e.g., 'cm', 'mm').
    count : int
        Number of measurements used for statistics.
    avg_width : float, optional
        Average width in the unit.
    avg_height : float, optional
        Average height in the unit.
    avg_area : float, optional
        Average area.
    min_area : float, optional
        Minimum area.
    max_area : float, optional
        Maximum area.
    area_unit : str, optional
        Area unit (e.g., 'cm2', 'mm2').
    """

    unit: str
    count: int = 0
    avg_width: Optional[float] = None
    avg_height: Optional[float] = None
    avg_area: Optional[float] = None
    min_area: Optional[float] = None
    max_area: Optional[float] = None
    area_unit: Optional[str] = None

    def as_dict(self) -> dict:
        """Return dict representation."""
        return {
            "unit": self.unit,
            "count": self.count,
            "avg_width": self.avg_width,
            "avg_height": self.avg_height,
            "avg_area": self.avg_area,
            "min_area": self.min_area,
            "max_area": self.max_area,
            "area_unit": self.area_unit,
        }


@dataclass
class MethodDistribution:
    """
    Count of sessions per detection method.
    
    Attributes
    ----------
    method_counts : dict
        {method_name: count}
    total_sessions : int
        Total sessions across all methods.
    """

    method_counts: Dict[str, int] = field(default_factory=dict)
    total_sessions: int = 0

    def get_percentage(self, method: str) -> float:
        """Return percentage for a specific method."""
        if self.total_sessions == 0:
            return 0.0
        count = self.method_counts.get(method, 0)
        return (count / self.total_sessions) * 100.0

    def as_dict(self) -> dict:
        """Return dict representation."""
        return {
            "method_counts": self.method_counts,
            "total_sessions": self.total_sessions,
            "percentages": {
                method: self.get_percentage(method)
                for method in self.method_counts
            },
        }


@dataclass
class SessionActivity:
    """
    Session activity over time.
    
    Provides daily, weekly, or monthly aggregation of session counts.
    
    Attributes
    ----------
    period : str
        'daily' | 'weekly' | 'monthly'
    activity_data : list[tuple[datetime, int]]
        List of (timestamp, session_count) tuples.
    """

    period: str = "daily"
    activity_data: List[tuple] = field(default_factory=list)

    def as_dict(self) -> dict:
        """Return dict representation."""
        return {
            "period": self.period,
            "data": [
                {"timestamp": ts.isoformat(), "count": count}
                for ts, count in self.activity_data
            ],
        }


@dataclass
class AnalyticsSummary:
    """
    Complete analytics summary covering all stored measurement data.
    
    Attributes
    ----------
    total_sessions : int
        Total number of measurement sessions in the database.
    total_objects : int
        Total number of objects detected across all sessions.
    total_measurements : int
        Total number of measurement records.
    successful_measurements : int
        Number of measurements with 'success' or 'partial' status.
    failed_measurements : int
        Number of failed measurements.
    dimension_stats : DimensionStats, optional
        Statistical summary for the most common unit.
    dimension_stats_by_unit : dict[str, DimensionStats]
        Statistics grouped by measurement unit.
    method_distribution : MethodDistribution
        Detection method distribution.
    recent_activity : SessionActivity
        Recent session activity.
    calibrated_sessions : int
        Number of sessions with a calibration profile.
    uncalibrated_sessions : int
        Number of sessions without calibration.
    class_distribution : dict[str, int]
        Count of detections per object class (YOLO only).
    """

    total_sessions: int = 0
    total_objects: int = 0
    total_measurements: int = 0
    successful_measurements: int = 0
    failed_measurements: int = 0
    dimension_stats: Optional[DimensionStats] = None
    dimension_stats_by_unit: Dict[str, DimensionStats] = field(default_factory=dict)
    method_distribution: MethodDistribution = field(default_factory=MethodDistribution)
    recent_activity: SessionActivity = field(default_factory=SessionActivity)
    calibrated_sessions: int = 0
    uncalibrated_sessions: int = 0
    class_distribution: Dict[str, int] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        """Return percentage of successful measurements."""
        if self.total_measurements == 0:
            return 0.0
        return (self.successful_measurements / self.total_measurements) * 100.0

    @property
    def has_data(self) -> bool:
        """Return True if any sessions exist."""
        return self.total_sessions > 0

    def as_dict(self) -> dict:
        """Return dict representation."""
        return {
            "total_sessions": self.total_sessions,
            "total_objects": self.total_objects,
            "total_measurements": self.total_measurements,
            "successful_measurements": self.successful_measurements,
            "failed_measurements": self.failed_measurements,
            "success_rate": self.success_rate,
            "dimension_stats": (
                self.dimension_stats.as_dict() if self.dimension_stats else None
            ),
            "dimension_stats_by_unit": {
                unit: stats.as_dict()
                for unit, stats in self.dimension_stats_by_unit.items()
            },
            "method_distribution": self.method_distribution.as_dict(),
            "recent_activity": self.recent_activity.as_dict(),
            "calibrated_sessions": self.calibrated_sessions,
            "uncalibrated_sessions": self.uncalibrated_sessions,
            "class_distribution": self.class_distribution,
        }

    def __repr__(self) -> str:
        return (
            f"AnalyticsSummary(sessions={self.total_sessions}, "
            f"objects={self.total_objects}, "
            f"success_rate={self.success_rate:.1f}%)"
        )
