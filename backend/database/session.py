"""Database engine/session factory."""
from __future__ import annotations

import logging
from contextlib import contextmanager

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from backend.config.settings import settings
from backend.database.models import Base
from pathlib import Path
from sqlalchemy.engine import make_url
# Register additive Attendance tables with the same metadata. This import has
# no relationship to monitoring-session tables or inference services.
from backend.database import attendance_models  # noqa: F401,E402

logger = logging.getLogger("eduguard.database.session")
# Ensure the parent directory exists for SQLite databases.
if settings.database_url.startswith("sqlite:///"):
    db_path = make_url(settings.database_url).database
    if db_path and db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if settings.database_url.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _add_missing_columns() -> None:
    """`Base.metadata.create_all()` only creates tables that don't exist yet
    — it does NOT add new columns to a table that already exists. This
    project has no formal migration tool (no Alembic), and across many
    development sessions new columns have been added to existing models
    (e.g. Track.role, Track.latest_risk_level, MonitoringSession.
    output_video_path/csv_report_path). On a pre-existing database file
    created before one of those additions, querying that column raises a
    real SQL error ("no such column: ...") — which surfaces as an API
    endpoint failing outright, exactly matching a real reported symptom
    ("Session History shows no data") that was actually a database-schema
    problem, not a Session History-specific bug at all.

    This adds any column present in the current SQLAlchemy models but
    missing from the actual on-disk table, via `ALTER TABLE ... ADD
    COLUMN`. It NEVER drops, renames, or modifies an existing column, and
    never touches existing row data — strictly additive, and a no-op once
    the schema is already current. Runs once at startup, after
    create_all() has already handled any brand-new tables."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue  # a brand-new table — create_all() above already created it in full
            existing_columns = {col["name"] for col in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing_columns:
                    continue
                try:
                    col_type = column.type.compile(dialect=engine.dialect)
                    conn.execute(text(f"ALTER TABLE {table.name} ADD COLUMN {column.name} {col_type}"))
                    logger.warning(
                        "Schema drift fixed: added missing column %s.%s (existing rows get NULL/default "
                        "for this column — this is expected for a column that didn't exist when they "
                        "were created).",
                        table.name, column.name,
                    )
                except Exception as exc:  # noqa: BLE001 — must never block startup; log loudly instead
                    logger.error(
                        "Could not add missing column %s.%s automatically: %s. The app may still fail on "
                        "queries touching this column — if so, this needs a manual ALTER TABLE or a fresh "
                        "database file.",
                        table.name, column.name, exc,
                    )


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    if settings.database_url.startswith("sqlite"):
        _add_missing_columns()


def get_db():
    """FastAPI dependency — yields a session, always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def db_session():
    """Non-FastAPI context-manager form, for scripts/services."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
