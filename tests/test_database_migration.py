from __future__ import annotations

import sqlite3
from pathlib import Path

from sqlalchemy import create_engine, inspect, text

import app.database as database_module
from app.database import Base


def test_ensure_missing_columns_migrates_legacy_sqlite_schema(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "legacy.db"
    # Create legacy schema without newer columns (status_tag, metadata_json,
    # alert_on_unknown, event_type, etc.).
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name VARCHAR(120) NOT NULL,
                role_or_status VARCHAR(80) NOT NULL DEFAULT 'Umum',
                additional_info TEXT,
                created_at DATETIME NOT NULL
            );
            CREATE TABLE cameras (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location_name VARCHAR(120) NOT NULL,
                brand VARCHAR(32) NOT NULL DEFAULT 'CUSTOM',
                source_type VARCHAR(16) NOT NULL DEFAULT 'rtsp',
                ip_address VARCHAR(255),
                port INTEGER,
                username VARCHAR(128),
                password_encrypted TEXT,
                rtsp_url VARCHAR(1000) NOT NULL,
                device_index INTEGER,
                is_active BOOLEAN NOT NULL DEFAULT 1,
                created_at DATETIME NOT NULL
            );
            CREATE TABLE detection_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                camera_id INTEGER NOT NULL,
                confidence_score FLOAT NOT NULL DEFAULT 0.0,
                is_known BOOLEAN NOT NULL DEFAULT 0,
                snapshot_path VARCHAR(500),
                detected_at DATETIME NOT NULL
            );
            """
        )

    test_engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    monkeypatch.setattr(database_module, "engine", test_engine)
    monkeypatch.setattr(database_module, "_is_sqlite", True)

    try:
        Base.metadata.create_all(bind=test_engine)
        database_module._ensure_missing_columns()

        inspector = inspect(test_engine)

        user_cols = {c["name"] for c in inspector.get_columns("users")}
        assert {"status_tag", "metadata_json"} <= user_cols

        camera_cols = {c["name"] for c in inspector.get_columns("cameras")}
        assert "alert_on_unknown" in camera_cols

        log_cols = {c["name"] for c in inspector.get_columns("detection_logs")}
        assert "event_type" in log_cols

        user_indexes = {i["name"] for i in inspector.get_indexes("users")}
        assert "ix_users_status_tag" in user_indexes
        log_indexes = {i["name"] for i in inspector.get_indexes("detection_logs")}
        assert "ix_detection_logs_event_type" in log_indexes

        with test_engine.connect() as conn:
            conn.execute(text("SELECT alert_on_unknown FROM cameras"))
    finally:
        test_engine.dispose()