"""SQLAlchemy engine, session factory, and dialect-specific tuning.

The application targets PostgreSQL.  SQLite remains supported so the test
suite can run against a throwaway file database without a server.
"""

from __future__ import annotations

import logging
from collections.abc import Generator

from sqlalchemy import DateTime, create_engine, event, inspect, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings

logger = logging.getLogger(__name__)

_is_sqlite = settings.resolved_database_url.startswith("sqlite")

_engine_options: dict[str, object] = {
    "echo": settings.database_echo,
    "pool_pre_ping": True,
}
if _is_sqlite:
    _engine_options["connect_args"] = {"check_same_thread": False, "timeout": 30}
else:
    # PostgreSQL: recycle connections before the server/proxy drops them and
    # keep a small pool suitable for the API plus stream workers.
    _engine_options.update(pool_size=5, max_overflow=10, pool_recycle=1800)

engine = create_engine(settings.resolved_database_url, **_engine_options)


if _is_sqlite:

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA busy_timeout=30000")
        finally:
            cursor.close()


SessionLocal = sessionmaker(
    bind=engine,
    class_=Session,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that always closes its session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _sql_default_for(column) -> str:  # type: ignore[no-untyped-def]
    """Render a safe SQL literal for a newly added NOT NULL column."""
    default = column.default
    if default is not None and default.is_scalar:
        value = default.arg
        if isinstance(value, bool):
            if _is_sqlite:
                return "1" if value else "0"
            return "TRUE" if value else "FALSE"
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, str):
            return "'" + value.replace("'", "''") + "'"

    # Callable defaults (e.g. utcnow) cannot be inlined.  A timestamp is the
    # only callable default currently used by the models.
    if default is not None and isinstance(column.type, DateTime):
        return "CURRENT_TIMESTAMP"
    return "''"


def _ensure_missing_columns() -> None:
    """Add any new model columns to pre-existing tables without dropping data."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())

    for table in Base.metadata.sorted_tables:
        if table.name not in existing_tables:
            continue

        existing_cols = {col["name"] for col in inspector.get_columns(table.name)}
        missing_cols = [col for col in table.columns if col.name not in existing_cols]
        existing_indexes = {idx["name"] for idx in inspector.get_indexes(table.name)}
        missing_indexes = [
            index
            for index in table.indexes
            if index.name and index.name not in existing_indexes
        ]

        if not missing_cols and not missing_indexes:
            continue

        for col in missing_cols:
            col_type = col.type.compile(dialect=engine.dialect)
            clause = f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col_type}'

            if not col.nullable:
                clause += f" NOT NULL DEFAULT {_sql_default_for(col)}"

            try:
                with engine.begin() as conn:
                    conn.execute(text(clause))
            except SQLAlchemyError:
                # Multiple workers may start at the same time.  Ignore the
                # duplicate-column error only when the column now exists.
                current_cols = {c["name"] for c in inspect(engine).get_columns(table.name)}
                if col.name not in current_cols:
                    raise
                logger.info(
                    "Table %s already has column %s (concurrent migration)",
                    table.name,
                    col.name,
                )
            else:
                logger.info("Migrated table %s: added column %s", table.name, col.name)

        for index in missing_indexes:
            try:
                with engine.begin() as conn:
                    index.create(bind=conn, checkfirst=True)
            except SQLAlchemyError:
                current_indexes = {
                    i["name"] for i in inspect(engine).get_indexes(table.name)
                }
                if index.name not in current_indexes:
                    raise
                logger.info(
                    "Table %s already has index %s (concurrent migration)",
                    table.name,
                    index.name,
                )
            else:
                logger.info("Migrated table %s: added index %s", table.name, index.name)


def init_db() -> None:
    # Import models so their metadata is registered before create_all.
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_missing_columns()
    logger.info("Database schema ready: %s", settings.resolved_database_url)
