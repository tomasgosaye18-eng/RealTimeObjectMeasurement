"""
history.history_filter
----------------------
Filter criteria builder for measurement session queries.

HistoryFilter provides a fluent interface for building complex
filter criteria without exposing database implementation details.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class HistoryFilter:
    """
    Filter criteria for measurement session queries.
    
    All fields are optional. Unset fields are ignored during queries.
    
    Attributes
    ----------
    name_query : str, optional
        Substring search on session name (case-insensitive).
    detection_method : str, optional
        Exact match: 'contour' | 'yolo' | 'unknown'
    status : str, optional
        Session status: 'active' | 'complete' | 'partial' | 'error'
    date_from : datetime, optional
        Include sessions created on or after this timestamp.
    date_to : datetime, optional
        Include sessions created on or before this timestamp.
    has_calibration : bool, optional
        If True, include only calibrated sessions.
        If False, include only uncalibrated sessions.
        If None, include both.
    min_objects : int, optional
        Minimum number of detected objects.
    max_objects : int, optional
        Maximum number of detected objects.
    page : int
        1-based page number for pagination.
    page_size : int
        Number of results per page.
    sort_desc : bool
        If True, sort by newest first. If False, oldest first.
    
    Example
    -------
    >>> from datetime import datetime, timedelta
    >>> filter = HistoryFilter(
    ...     name_query="test",
    ...     detection_method="yolo",
    ...     date_from=datetime.now() - timedelta(days=7),
    ...     page=1,
    ...     page_size=50,
    ... )
    """

    name_query: Optional[str] = None
    detection_method: Optional[str] = None
    status: Optional[str] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    has_calibration: Optional[bool] = None
    min_objects: Optional[int] = None
    max_objects: Optional[int] = None
    page: int = 1
    page_size: int = 50
    sort_desc: bool = True

    def with_name(self, query: str) -> "HistoryFilter":
        """Set name query and return self for chaining."""
        self.name_query = query
        return self

    def with_method(self, method: str) -> "HistoryFilter":
        """Set detection method and return self for chaining."""
        self.detection_method = method
        return self

    def with_status(self, status: str) -> "HistoryFilter":
        """Set status filter and return self for chaining."""
        self.status = status
        return self

    def with_date_range(
        self,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
    ) -> "HistoryFilter":
        """Set date range and return self for chaining."""
        self.date_from = date_from
        self.date_to = date_to
        return self

    def with_calibration(self, has_calibration: bool) -> "HistoryFilter":
        """Filter by calibration presence and return self for chaining."""
        self.has_calibration = has_calibration
        return self

    def with_object_range(
        self,
        min_objects: Optional[int] = None,
        max_objects: Optional[int] = None,
    ) -> "HistoryFilter":
        """Set object count range and return self for chaining."""
        self.min_objects = min_objects
        self.max_objects = max_objects
        return self

    def with_pagination(
        self,
        page: int = 1,
        page_size: int = 50,
    ) -> "HistoryFilter":
        """Set pagination parameters and return self for chaining."""
        self.page = max(1, page)
        self.page_size = max(1, min(500, page_size))
        return self

    def sort_by_newest(self) -> "HistoryFilter":
        """Sort by newest first and return self for chaining."""
        self.sort_desc = True
        return self

    def sort_by_oldest(self) -> "HistoryFilter":
        """Sort by oldest first and return self for chaining."""
        self.sort_desc = False
        return self

    def is_empty(self) -> bool:
        """Return True if no filters are set (excluding pagination)."""
        return all(
            v is None
            for v in [
                self.name_query,
                self.detection_method,
                self.status,
                self.date_from,
                self.date_to,
                self.has_calibration,
                self.min_objects,
                self.max_objects,
            ]
        )

    def as_dict(self) -> dict:
        """Return a dict representation of active filters."""
        result = {}
        if self.name_query:
            result["name_query"] = self.name_query
        if self.detection_method:
            result["detection_method"] = self.detection_method
        if self.status:
            result["status"] = self.status
        if self.date_from:
            result["date_from"] = self.date_from.isoformat()
        if self.date_to:
            result["date_to"] = self.date_to.isoformat()
        if self.has_calibration is not None:
            result["has_calibration"] = self.has_calibration
        if self.min_objects is not None:
            result["min_objects"] = self.min_objects
        if self.max_objects is not None:
            result["max_objects"] = self.max_objects
        result["page"] = self.page
        result["page_size"] = self.page_size
        result["sort_desc"] = self.sort_desc
        return result

    def __repr__(self) -> str:
        active = []
        if self.name_query:
            active.append(f"name='{self.name_query}'")
        if self.detection_method:
            active.append(f"method='{self.detection_method}'")
        if self.status:
            active.append(f"status='{self.status}'")
        if self.date_from or self.date_to:
            active.append("date_range")
        if self.has_calibration is not None:
            active.append(f"calibrated={self.has_calibration}")

        if active:
            filters_str = ", ".join(active)
            return f"HistoryFilter({filters_str}, page={self.page})"
        else:
            return f"HistoryFilter(no filters, page={self.page})"
