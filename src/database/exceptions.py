"""
database.exceptions
-------------------
Custom exception hierarchy for Phase 10 database operations.

All database-related errors inherit from DatabaseError, allowing
consumers to catch all database failures with a single except clause
while also supporting fine-grained error handling.

Exception Hierarchy
-------------------
DatabaseError
├── DatabaseConnectionError    # Connection and initialization failures
├── DatabaseIntegrityError     # Foreign key and constraint violations
├── DatabaseQueryError         # Query execution failures
└── DatabaseMigrationError     # Schema migration failures
"""


class DatabaseError(Exception):
    """
    Base exception for all database operations.
    
    Catch this to handle any database-related error generically.
    """
    
    def __init__(self, message: str, cause: Exception = None):
        super().__init__(message)
        self.cause = cause


class DatabaseConnectionError(DatabaseError):
    """
    Raised when the database cannot be opened or is unavailable.
    
    Examples
    --------
    - Database file is locked by another process
    - Insufficient permissions to create/access database file
    - Corrupted database file
    - Parent directory does not exist
    """
    pass


class DatabaseIntegrityError(DatabaseError):
    """
    Raised when a database constraint is violated.
    
    Examples
    --------
    - Foreign key constraint violation
    - Unique constraint violation
    - NOT NULL constraint violation
    - Check constraint violation
    """
    pass


class DatabaseQueryError(DatabaseError):
    """
    Raised when a query execution fails.
    
    Examples
    --------
    - Invalid filter parameters
    - SQL syntax error (should not happen with SQLAlchemy ORM)
    - Database is in an inconsistent state
    """
    pass


class DatabaseMigrationError(DatabaseError):
    """
    Raised when database schema migration fails.
    
    Examples
    --------
    - Cannot create tables
    - Cannot add columns
    - Cannot modify existing schema
    """
    pass
