"""
history.history_service
-----------------------
Unified facade combining all history operations.

HistoryService is the recommended entry point for GUI components
and other high-level consumers. It combines HistoryManager,
HistorySearch, and HistoryFilter into one convenient interface.
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from src.database.database_manager import DatabaseManager
from src.database.models import MeasurementSession
from src.database.repositories.session_repository import SessionRepository
from src.history.history_filter import HistoryFilter
from src.history.history_manager import HistoryManager
from src.history.history_search import HistorySearch

logger = logging.getLogger(__name__)


class HistoryService:
    """
    Unified service for all measurement history operations.
    
    Combines retrieval, search, filtering, and deletion into one
    high-level interface suitable for GUI consumption.
    
    Parameters
    ----------
    db_manager : DatabaseManager
        Initialized database manager.
    
    Example
    -------
    >>> from src.database import DatabaseManager
    >>> from src.history import HistoryService
    >>> 
    >>> db = DatabaseManager()
    >>> db.initialize()
    >>> 
    >>> service = HistoryService(db)
    >>> sessions, total = service.get_recent_sessions(page=1, page_size=20)
    >>> 
    >>> # Filter by date and method
    >>> from datetime import datetime, timedelta
    >>> date_from = datetime.now() - timedelta(days=7)
    >>> sessions, total = service.filter_sessions(
    ...     date_from=date_from,
    ...     detection_method="yolo"
    ... )
    """

    def __init__(self, db_manager: DatabaseManager):
        self.db_manager = db_manager
        self.manager = HistoryManager(db_manager)
        self.search = HistorySearch(db_manager)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get_recent_sessions(
        self,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Get the most recent measurement sessions.
        
        Parameters
        ----------
        page : int
            1-based page number.
        page_size : int
            Results per page.
        
        Returns
        -------
        (list[MeasurementSession], total_count)
        """
        return self.manager.get_all_sessions(
            page=page,
            page_size=page_size,
            sort_desc=True,
        )

    def get_session_detail(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve complete detail for a session.
        
        Parameters
        ----------
        session_id : str
            The session identifier.
        
        Returns
        -------
        dict or None
            Contains session, measurements, detections, calibration, reports.
        """
        return self.manager.get_session_detail(session_id)

    def get_total_count(self) -> int:
        """Return the total number of stored sessions."""
        return self.manager.get_total_session_count()

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search_by_name(
        self,
        query: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Search sessions by name (case-insensitive).
        
        Parameters
        ----------
        query : str
            Search string.
        page : int
            1-based page number.
        page_size : int
            Results per page.
        
        Returns
        -------
        (list[MeasurementSession], total_count)
        """
        return self.search.search_by_name(query, page, page_size)

    def search_by_session_id(self, session_id: str) -> Optional[MeasurementSession]:
        """Find a session by its exact ID."""
        return self.search.search_by_session_id(session_id)

    def search_by_class(
        self,
        class_name: str,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[MeasurementSession], int]:
        """Find sessions containing detections of a specific class."""
        return self.search.search_by_class_name(class_name, page, page_size)

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def filter_sessions(
        self,
        name_query: Optional[str] = None,
        detection_method: Optional[str] = None,
        status: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
        has_calibration: Optional[bool] = None,
        page: int = 1,
        page_size: int = 50,
        sort_desc: bool = True,
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Filter sessions by multiple criteria.
        
        Parameters
        ----------
        name_query : str, optional
            Substring search on session name.
        detection_method : str, optional
            'contour' | 'yolo' | 'unknown'
        status : str, optional
            'active' | 'complete' | 'partial' | 'error'
        date_from : datetime, optional
            Minimum creation timestamp.
        date_to : datetime, optional
            Maximum creation timestamp.
        has_calibration : bool, optional
            Filter by calibration presence.
        page : int
            1-based page number.
        page_size : int
            Results per page.
        sort_desc : bool
            Newest first when True.
        
        Returns
        -------
        (list[MeasurementSession], total_count)
        """
        try:
            with self.db_manager.session_scope() as db_session:
                query = db_session.query(MeasurementSession)

                # Apply filters
                if name_query:
                    query = query.filter(
                        MeasurementSession.name.ilike(f"%{name_query}%")
                    )
                if detection_method:
                    query = query.filter(
                        MeasurementSession.detection_method == detection_method
                    )
                if status:
                    query = query.filter(MeasurementSession.status == status)
                if date_from:
                    query = query.filter(MeasurementSession.created_at >= date_from)
                if date_to:
                    query = query.filter(MeasurementSession.created_at <= date_to)
                if has_calibration is not None:
                    if has_calibration:
                        query = query.filter(
                            MeasurementSession.calibration_id.isnot(None)
                        )
                    else:
                        query = query.filter(
                            MeasurementSession.calibration_id.is_(None)
                        )

                # Sort
                if sort_desc:
                    query = query.order_by(MeasurementSession.created_at.desc())
                else:
                    query = query.order_by(MeasurementSession.created_at.asc())

                # Paginate
                total_count = query.count()
                offset = (max(1, page) - 1) * page_size
                sessions = query.offset(offset).limit(page_size).all()

                return sessions, total_count

        except Exception as e:
            logger.error("Filter sessions failed: %s", e)
            return [], 0

    def apply_filter(
        self, filter_obj: HistoryFilter
    ) -> Tuple[List[MeasurementSession], int]:
        """
        Apply a HistoryFilter object to retrieve sessions.
        
        Parameters
        ----------
        filter_obj : HistoryFilter
            Configured filter instance.
        
        Returns
        -------
        (list[MeasurementSession], total_count)
        """
        return self.filter_sessions(
            name_query=filter_obj.name_query,
            detection_method=filter_obj.detection_method,
            status=filter_obj.status,
            date_from=filter_obj.date_from,
            date_to=filter_obj.date_to,
            has_calibration=filter_obj.has_calibration,
            page=filter_obj.page,
            page_size=filter_obj.page_size,
            sort_desc=filter_obj.sort_desc,
        )

    # ------------------------------------------------------------------
    # Deletion
    # ------------------------------------------------------------------

    def delete_session(self, session_id: str) -> Tuple[bool, str]:
        """
        Delete a single session.
        
        Parameters
        ----------
        session_id : str
            Session identifier.
        
        Returns
        -------
        (success: bool, message: str)
        """
        return self.manager.delete_session(session_id)

    def delete_multiple(
        self, session_ids: List[str]
    ) -> Tuple[int, int, List[str]]:
        """
        Delete multiple sessions.
        
        Parameters
        ----------
        session_ids : list[str]
            Session identifiers to delete.
        
        Returns
        -------
        (deleted_count, failed_count, error_messages)
        """
        return self.manager.delete_multiple_sessions(session_ids)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_method_distribution(self) -> Dict[str, int]:
        """
        Return count of sessions per detection method.
        
        Returns
        -------
        dict
            {method: count}
        """
        try:
            with self.db_manager.session_scope() as db_session:
                repo = SessionRepository(db_session)
                return repo.get_method_distribution()
        except Exception as e:
            logger.error("Get method distribution failed: %s", e)
            return {}

    def session_exists(self, session_id: str) -> bool:
        """Check if a session exists in the database."""
        return self.manager.session_exists(session_id)
