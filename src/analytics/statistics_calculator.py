"""
analytics.statistics_calculator
--------------------------------
Per-unit statistical computations over ObjectMeasurement records.

StatisticsCalculator groups measurements by unit before computing
statistics to avoid mixing incompatible values (e.g., mm and cm).

Invalid measurements (failed status, None dimensions) are excluded
from all statistical calculations.
"""

import logging
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from src.analytics.analytics_models import DimensionStats
from src.database.models import ObjectMeasurement

logger = logging.getLogger(__name__)


class StatisticsCalculator:
    """
    Compute statistical summaries over ObjectMeasurement records.
    
    Parameters
    ----------
    db_session : Session
        Active SQLAlchemy session.
    """

    # Only these statuses contribute to physical measurement statistics
    VALID_STATUSES = frozenset({"success", "partial"})

    def __init__(self, db_session: Session):
        self.db_session = db_session

    def compute_by_unit(self) -> Dict[str, DimensionStats]:
        """
        Compute statistics grouped by measurement unit.
        
        Each group contains only successful measurements with matching
        length units to prevent mixing incompatible values.
        
        Returns
        -------
        dict[str, DimensionStats]
            Keyed by length_unit (e.g., 'cm', 'mm', 'm', 'in').
            Empty dict if no valid measurements exist.
        """
        # Retrieve all valid measurements
        valid_measurements = (
            self.db_session
            .query(ObjectMeasurement)
            .filter(
                ObjectMeasurement.measurement_status.in_(self.VALID_STATUSES),
                ObjectMeasurement.width.isnot(None),
                ObjectMeasurement.height.isnot(None),
                ObjectMeasurement.area.isnot(None),
            )
            .all()
        )

        if not valid_measurements:
            return {}

        # Group by unit
        groups: Dict[str, List[ObjectMeasurement]] = {}
        for m in valid_measurements:
            unit = m.length_unit or "unknown"
            groups.setdefault(unit, []).append(m)

        # Compute stats per group
        result: Dict[str, DimensionStats] = {}
        for unit, measurements in groups.items():
            result[unit] = self._compute_stats_for_group(unit, measurements)

        return result

    def compute_overall(
        self,
        preferred_unit: Optional[str] = None,
    ) -> Optional[DimensionStats]:
        """
        Compute statistics for the most common unit group, or a preferred unit.
        
        Parameters
        ----------
        preferred_unit : str, optional
            If provided, compute stats only for this unit.
            If None, use the unit with the most measurements.
        
        Returns
        -------
        DimensionStats or None
            None if no valid measurements exist for the requested unit.
        """
        by_unit = self.compute_by_unit()

        if not by_unit:
            return None

        if preferred_unit and preferred_unit in by_unit:
            return by_unit[preferred_unit]

        # Pick the unit with the most measurements
        dominant_unit = max(by_unit.keys(), key=lambda u: by_unit[u].count)
        return by_unit[dominant_unit]

    def compute_total_counts(self) -> Dict[str, int]:
        """
        Return total and broken-down measurement counts.
        
        Returns
        -------
        dict
            Keys: total, successful, failed, with_dimensions
        """
        from sqlalchemy import func

        total = (
            self.db_session
            .query(func.count(ObjectMeasurement.id))
            .scalar() or 0
        )

        successful = (
            self.db_session
            .query(func.count(ObjectMeasurement.id))
            .filter(ObjectMeasurement.measurement_status.in_(self.VALID_STATUSES))
            .scalar() or 0
        )

        with_dimensions = (
            self.db_session
            .query(func.count(ObjectMeasurement.id))
            .filter(
                ObjectMeasurement.measurement_status.in_(self.VALID_STATUSES),
                ObjectMeasurement.width.isnot(None),
                ObjectMeasurement.height.isnot(None),
                ObjectMeasurement.area.isnot(None),
            )
            .scalar() or 0
        )

        return {
            "total": total,
            "successful": successful,
            "failed": total - successful,
            "with_dimensions": with_dimensions,
        }

    def compute_unit_counts(self) -> Dict[str, int]:
        """
        Return count of valid measurements per length_unit.
        
        Returns
        -------
        dict
            {unit: count}
        """
        from sqlalchemy import func

        rows = (
            self.db_session
            .query(
                ObjectMeasurement.length_unit,
                func.count(ObjectMeasurement.id),
            )
            .filter(
                ObjectMeasurement.measurement_status.in_(self.VALID_STATUSES)
            )
            .group_by(ObjectMeasurement.length_unit)
            .all()
        )

        return {unit: count for unit, count in rows if unit}

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _compute_stats_for_group(
        self,
        unit: str,
        measurements: List[ObjectMeasurement],
    ) -> DimensionStats:
        """
        Compute statistics for a list of measurements with the same unit.
        
        Parameters
        ----------
        unit : str
            The shared length unit.
        measurements : list[ObjectMeasurement]
            Measurements to compute statistics over.
        
        Returns
        -------
        DimensionStats
        """
        n = len(measurements)
        if n == 0:
            return DimensionStats(unit=unit, count=0)

        widths = [m.width for m in measurements if m.width is not None]
        heights = [m.height for m in measurements if m.height is not None]
        areas = [m.area for m in measurements if m.area is not None]

        # Determine area unit from first record
        area_unit = measurements[0].area_unit if measurements else None

        stats = DimensionStats(
            unit=unit,
            count=n,
            area_unit=area_unit,
        )

        if widths:
            stats.avg_width = sum(widths) / len(widths)
        if heights:
            stats.avg_height = sum(heights) / len(heights)
        if areas:
            stats.avg_area = sum(areas) / len(areas)
            stats.min_area = min(areas)
            stats.max_area = max(areas)

        return stats
