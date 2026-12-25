"""
database.database_manager
-------------------------
Core database initialization and connection management for Phase 10.

DatabaseManager is the entry point for all database operations.
It handles:
- Database file creation
- Schema initialization
- Connection pooling
- Transaction management
- Safe shutdown

Usage
-----
    from src.database import DatabaseManager

    db = DatabaseManager()
    db.initialize()

    # Use context manager for transactions
    with db.session_scope() as session:
        # Perform database operations
        pass

    # Cleanup
    db.shutdown()
"""

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.database.database_config import (
    DEFAULT_DATABASE_PATH,
    CONNECTION_TIMEOUT,
    ENABLE_FOREIGN_KEYS,
    ENABLE_WAL_MODE,
)
from src.database.exceptions import (
    DatabaseConnectionError,
    DatabaseError,
    DatabaseMigrationError,
)
from src.database.models import Base

logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Manages database lifecycle and connection pooling.
    
    Parameters
    ----------
    database_path : Path or str, optional
        Path to the SQLite database file.
        Defaults to 'data/measurements.db' (created if missing).
    echo : bool, optional
        If True, log all SQL statements (for debugging).
        Default: False.
    
    Attributes
    ----------
    database_path : Path
        Resolved absolute path to the database file.
    engine : Engine or None
        SQLAlchemy engine once initialized.
    SessionLocal : sessionmaker or None
        Session factory for creating new sessions.
    
    Example
    -------
    >>> db = DatabaseManager()
    >>> db.initialize()
    >>> with db.session_scope() as session:
    ...     # Use session here
    ...     pass
    >>> db.shutdown()
    """

    def __init__(
        self,
        database_path: Optional[Path | str] = None,
        echo: bool = False,
    ):
        if database_path is None:
            # Resolve relative to project root via the settings singleton
            from config.settings import settings
            self.database_path = settings.DATABASE_PATH
        else:
            self.database_path = Path(database_path).resolve()

        self.echo = echo
        self.engine: Optional[Engine] = None
        self.SessionLocal: Optional[sessionmaker] = None
        self._initialized = False

        logger.debug(
            "DatabaseManager created with path: %s",
            self.database_path
        )

    def initialize(self) -> None:
        """
        Initialize the database: create file, tables, and configure engine.
        
        Safe to call multiple times (idempotent).
        
        Raises
        ------
        DatabaseConnectionError
            If the database file cannot be created or accessed.
        DatabaseMigrationError
            If table creation fails.
        """
        if self._initialized:
            logger.debug("Database already initialized")
            return

        try:
            # Ensure parent directory exists
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Database directory: %s",
                self.database_path.parent
            )

            # Build connection URL
            database_url = f"sqlite:///{self.database_path}"

            # Create engine with proper settings
            self.engine = create_engine(
                database_url,
                echo=self.echo,
                connect_args={
                    "timeout": CONNECTION_TIMEOUT,
                    "check_same_thread": False,  # Allow multi-threaded access
                },
                poolclass=StaticPool,  # Recommended for SQLite
            )

            # Register SQLite event listeners
            self._configure_sqlite_events()

            # Create all tables
            self._create_tables()

            # Create session factory
            self.SessionLocal = sessionmaker(
                bind=self.engine,
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
            )

            self._initialized = True
            logger.info(
                "Database initialized successfully: %s",
                self.database_path
            )

        except Exception as e:
            logger.error("Database initialization failed: %s", e)
            raise DatabaseConnectionError(
                f"Failed to initialize database: {e}",
                cause=e,
            ) from e

    def _configure_sqlite_events(self) -> None:
        """Register SQLite-specific event listeners."""
        if self.engine is None:
            return

        @event.listens_for(self.engine, "connect")
        def set_sqlite_pragma(dbapi_conn, connection_record):
            """Set SQLite pragmas on each new connection."""
            cursor = dbapi_conn.cursor()

            # Enable foreign key constraints
            if ENABLE_FOREIGN_KEYS:
                cursor.execute("PRAGMA foreign_keys=ON")

            # Enable WAL mode for better concurrency
            if ENABLE_WAL_MODE:
                cursor.execute("PRAGMA journal_mode=WAL")

            # Reasonable cache size (10MB)
            cursor.execute("PRAGMA cache_size=-10000")

            cursor.close()

        logger.debug("SQLite event listeners registered")

    def _create_tables(self) -> None:
        """
        Create all tables if they don't exist.
        
        Raises
        ------
        DatabaseMigrationError
            If table creation fails.
        """
        if self.engine is None:
            raise DatabaseMigrationError("Engine not initialized")

        try:
            Base.metadata.create_all(bind=self.engine)
            logger.info("Database tables created/verified")
        except Exception as e:
            logger.error("Table creation failed: %s", e)
            raise DatabaseMigrationError(
                f"Failed to create tables: {e}",
                cause=e,
            ) from e

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """
        Context manager providing a transactional database session.
        
        Automatically commits on success or rolls back on exception.
        
        Yields
        ------
        Session
            SQLAlchemy session for database operations.
        
        Example
        -------
        >>> with db.session_scope() as session:
        ...     obj = session.query(MeasurementSession).first()
        ...     # Changes are committed automatically on exit
        
        Raises
        ------
        DatabaseConnectionError
            If the database is not initialized.
        DatabaseError
            If a database operation fails.
        """
        if not self._initialized or self.SessionLocal is None:
            raise DatabaseConnectionError(
                "Database not initialized. Call initialize() first."
            )

        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error("Transaction rolled back due to error: %s", e)
            raise DatabaseError(
                f"Database operation failed: {e}",
                cause=e,
            ) from e
        finally:
            session.close()

    def health_check(self) -> bool:
        """
        Verify that the database connection is working.
        
        Returns
        -------
        bool
            True if the database is accessible and functional.
        """
        if not self._initialized or self.engine is None:
            return False

        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("SELECT 1")).fetchone()
                return result is not None and result[0] == 1
        except Exception as e:
            logger.error("Health check failed: %s", e)
            return False

    def get_session_count(self) -> int:
        """
        Return the total number of measurement sessions in the database.
        
        Returns
        -------
        int
            Number of session records.
        """
        if not self._initialized:
            return 0

        try:
            with self.session_scope() as session:
                from src.database.models import MeasurementSession
                count = session.query(MeasurementSession).count()
                return count
        except Exception as e:
            logger.error("Failed to count sessions: %s", e)
            return 0

    def shutdown(self) -> None:
        """
        Close database connections and dispose of the engine.
        
        Safe to call multiple times.
        """
        if self.engine is not None:
            self.engine.dispose()
            logger.info("Database engine disposed")

        self._initialized = False
        self.engine = None
        self.SessionLocal = None

    def __repr__(self) -> str:
        return (
            f"DatabaseManager(path={self.database_path}, "
            f"initialized={self._initialized})"
        )
