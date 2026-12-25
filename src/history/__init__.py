"""
history
-------
Phase 10 — Measurement history management and query system.

This package provides high-level services for retrieving, filtering,
searching, and managing measurement session history.

Public API
----------
HistoryManager
    Main service for history operations.
HistoryFilter
    Filter criteria builder for session queries.
HistorySearch
    Text-based search operations.
HistoryService
    Combined search, filter, and retrieval service.

Usage
-----
    from src.history import HistoryService
    from src.database import DatabaseManager

    db = DatabaseManager()
    db.initialize()

    service = HistoryService(db)
    
    # Get recent sessions
    sessions, total = service.get_recent_sessions(page=1, page_size=20)
    
    # Search by name
    sessions, total = service.search_by_name("test", page=1)
    
    # Filter by date range
    from datetime import datetime, timedelta
    date_from = datetime.now() - timedelta(days=7)
    sessions, total = service.filter_sessions(
        date_from=date_from,
        detection_method="yolo"
    )
"""

from src.history.history_manager import HistoryManager
from src.history.history_filter import HistoryFilter
from src.history.history_search import HistorySearch
from src.history.history_service import HistoryService

__all__ = [
    "HistoryManager",
    "HistoryFilter",
    "HistorySearch",
    "HistoryService",
]
