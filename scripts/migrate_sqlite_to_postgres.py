"""Copy all data from the legacy SQLite database into PostgreSQL.

The PostgreSQL schema is created from the SQLAlchemy models, then every row is
copied in foreign-key order.  Primary-key sequences are realigned afterwards so
new inserts do not collide with the migrated ids.

Usage
-----
    python scripts/migrate_sqlite_to_postgres.py
    python scripts/migrate_sqlite_to_postgres.py --source data/face_recognition.db
    python scripts/migrate_sqlite_to_postgres.py --truncate

``--truncate`` empties the PostgreSQL tables first, which makes the script safe
to re-run.  Without it, existing rows are left untouched and duplicate primary
keys abort the copy.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import settings  # noqa: E402
from app.database import Base  # noqa: E402
from app import models  # noqa: E402,F401  (registers the metadata)

# Parents before children so foreign keys always resolve.
TABLE_ORDER = (
    "organizations",
    "users",
    "face_embeddings",
    "cameras",
    "detection_logs",
)


def _sqlite_engine(path: Path) -> Engine:
    return create_engine(f"sqlite:///{path.as_posix()}")


def _copy_table(source: Engine, target: Engine, table_name: str, *, truncate: bool) -> int:
    table = Base.metadata.tables[table_name]
    model_columns = [column.name for column in table.columns]

    with source.connect() as src:
        existing = {row[1] for row in src.execute(text(f'PRAGMA table_info("{table_name}")'))}
        columns = [name for name in model_columns if name in existing]
        if not columns:
            print(f"  [SKIP] {table_name}: no matching columns in source")
            return 0
        quoted = ", ".join(f'"{name}"' for name in columns)
        rows = src.execute(text(f'SELECT {quoted} FROM "{table_name}"')).mappings().all()

    with target.begin() as dst:
        if truncate:
            dst.execute(
                text(f'TRUNCATE TABLE "{table_name}" RESTART IDENTITY CASCADE')
            )
        if rows:
            dst.execute(table.insert(), [dict(row) for row in rows])

    print(f"  [OK]   {table_name}: {len(rows)} rows")
    return len(rows)


def _reset_sequences(target: Engine) -> None:
    """Point each id sequence at max(id) + 1 after an explicit-id copy."""
    inspector = inspect(target)
    with target.begin() as conn:
        for table_name in TABLE_ORDER:
            if table_name not in inspector.get_table_names():
                continue
            pk = inspector.get_pk_constraint(table_name).get("constrained_columns") or []
            if pk != ["id"]:
                continue
            conn.execute(
                text(
                    "SELECT setval("
                    "pg_get_serial_sequence(:tbl, 'id'), "
                    "COALESCE((SELECT MAX(id) FROM " + f'"{table_name}"' + "), 1), "
                    "true)"
                ),
                {"tbl": table_name},
            )
    print("  [OK]   sequences realigned")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=BASE_DIR / "data" / "face_recognition.db",
        help="Path to the legacy SQLite database file.",
    )
    parser.add_argument(
        "--truncate",
        action="store_true",
        help="Empty the PostgreSQL tables before copying (safe re-run).",
    )
    args = parser.parse_args()

    if not args.source.exists():
        print(f"[ERROR] Source database not found: {args.source}")
        return 1

    target_url = settings.resolved_database_url
    if target_url.startswith("sqlite"):
        print("[ERROR] DATABASE_URL still points at SQLite; nothing to migrate into.")
        return 1

    print(f"Source : {args.source}")
    print(f"Target : {target_url.split('@')[-1]}")
    print("Creating schema on PostgreSQL...")
    target = create_engine(target_url)
    Base.metadata.create_all(bind=target)

    print("Copying rows...")
    source = _sqlite_engine(args.source)
    total = 0
    try:
        for table_name in TABLE_ORDER:
            total += _copy_table(source, target, table_name, truncate=args.truncate)
        _reset_sequences(target)
    finally:
        source.dispose()
        target.dispose()

    print(f"Done. {total} rows migrated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
