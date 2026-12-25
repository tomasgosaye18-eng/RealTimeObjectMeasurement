"""
database.database_config
------------------------
Configuration constants for the Phase 10 database system.

All database paths, connection settings, and default values are
centralized here to avoid hardcoding throughout the codebase.
"""

from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Database Location
# ---------------------------------------------------------------------------

# Default database directory (relative to project root)
DEFAULT_DATABASE_DIR: Final[str] = "data"

# Database filename
DATABASE_FILENAME: Final[str] = "measurements.db"

# Full default path (can be overridden via DatabaseManager constructor)
DEFAULT_DATABASE_PATH: Final[Path] = Path(DEFAULT_DATABASE_DIR) / DATABASE_FILENAME

# ---------------------------------------------------------------------------
# SQLite Connection Settings
# ---------------------------------------------------------------------------

# Connection pool settings
POOL_SIZE: Final[int] = 5
MAX_OVERFLOW: Final[int] = 10

# Connection timeout (seconds)
CONNECTION_TIMEOUT: Final[int] = 30

# Enable foreign key constraints (critical for data integrity)
ENABLE_FOREIGN_KEYS: Final[bool] = True

# Enable write-ahead logging for better concurrency
ENABLE_WAL_MODE: Final[bool] = True

# ---------------------------------------------------------------------------
# Query Configuration
# ---------------------------------------------------------------------------

# Default page size for paginated queries
DEFAULT_PAGE_SIZE: Final[int] = 50

# Maximum page size (prevent memory exhaustion)
MAX_PAGE_SIZE: Final[int] = 500

# Default sorting
DEFAULT_SORT_COLUMN: Final[str] = "created_at"
DEFAULT_SORT_ORDER: Final[str] = "desc"

# ---------------------------------------------------------------------------
# Schema Version
# ---------------------------------------------------------------------------

# Current database schema version (for future migrations)
SCHEMA_VERSION: Final[int] = 1
