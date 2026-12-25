"""
database.migrations
-------------------
Schema versioning and migration support for Phase 10.

The current approach is table-creation-based: SQLAlchemy's
metadata.create_all() creates all tables that don't yet exist.

A schema_version table tracks the current version so future
migrations can apply delta changes in order.

Currently at schema version 1 (initial Phase 10 schema).
"""

import logging
from typing import Optional

from sqlalchemy import Column, Integer, String, DateTime, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from src.database.database_config import SCHEMA_VERSION
from src.database.exceptions import DatabaseMigrationError

logger = logging.getLogger(__name__)


def get_current_version(session: Session) -> Optional[int]:
    """
    Read the current schema version from the database.
    
    Returns None if the schema_version table doesn't exist yet.
    
    Parameters
    ----------
    session : Session
        Active SQLAlchemy session.
    
    Returns
    -------
    int or None
        Current schema version, or None if no version is recorded.
    """
    try:
        result = session.execute(
            text("SELECT version FROM schema_version ORDER BY id DESC LIMIT 1")
        ).fetchone()
        return int(result[0]) if result else None
    except Exception:
        # Table doesn't exist yet
        return None


def ensure_schema_version_table(engine: Engine) -> None:
    """
    Create the schema_version table if it doesn't exist.
    
    Parameters
    ----------
    engine : Engine
        SQLAlchemy engine.
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS schema_version (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version INTEGER NOT NULL,
                    applied_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    description TEXT
                )
            """))
            conn.commit()
        logger.debug("schema_version table ensured")
    except Exception as e:
        logger.error("Failed to create schema_version table: %s", e)


def record_schema_version(session: Session, version: int, description: str) -> None:
    """
    Record a schema version application.
    
    Parameters
    ----------
    session : Session
        Active SQLAlchemy session.
    version : int
        Schema version number to record.
    description : str
        Human-readable description of this version.
    """
    try:
        session.execute(
            text(
                "INSERT INTO schema_version (version, description) VALUES (:v, :d)"
            ),
            {"v": version, "d": description},
        )
        logger.info("Recorded schema version %d: %s", version, description)
    except Exception as e:
        logger.error("Failed to record schema version: %s", e)
        raise DatabaseMigrationError(
            f"Cannot record schema version {version}: {e}"
        ) from e


def run_migrations(engine: Engine, session: Session) -> None:
    """
    Apply any pending schema migrations.
    
    For Phase 10, this only ensures version 1 is recorded after
    initial table creation.
    
    Parameters
    ----------
    engine : Engine
        SQLAlchemy engine.
    session : Session
        Active SQLAlchemy session.
    """
    ensure_schema_version_table(engine)

    current = get_current_version(session)

    if current is None:
        # Fresh database — record initial version
        record_schema_version(
            session,
            1,
            "Phase 10 initial schema: measurement_sessions, "
            "object_measurements, detection_records, "
            "calibration_records, report_records",
        )
        logger.info("Applied schema version 1 (initial Phase 10 schema)")

    elif current < SCHEMA_VERSION:
        # Future migrations will be applied here in order
        logger.info(
            "Schema is at version %d, target is %d",
            current,
            SCHEMA_VERSION,
        )
        # No delta migrations in Phase 10
    else:
        logger.debug("Schema is current (version %d)", current)
