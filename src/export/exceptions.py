"""
export.exceptions
-----------------
Custom exception hierarchy for Phase 10 export operations.
"""


class ExportError(Exception):
    """
    Base exception for all export operations.
    
    Catch this to handle any export-related error generically.
    """

    def __init__(self, message: str, cause: Exception = None):
        super().__init__(message)
        self.cause = cause


class ExportValidationError(ExportError):
    """
    Raised when export inputs fail validation.
    
    Examples
    --------
    - Session ID not found in the database
    - Output directory cannot be created or written to
    - Invalid export format requested
    - No data available to export
    """
    pass


class ExportWriteError(ExportError):
    """
    Raised when writing the export file fails.
    
    Examples
    --------
    - Disk full
    - File already locked by another process
    - Insufficient permissions
    """
    pass
