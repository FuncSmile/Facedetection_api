from __future__ import annotations

from pathlib import Path

import pytest

from app.models import Camera
from app.schemas import CameraCreate
from app.security import decrypt_secret, encrypt_secret
from app.services.camera_source import (
    display_camera_url,
    full_url_from_prepared,
    prepare_camera_source,
    resolve_camera_url,
)
from app.utils import mask_url, resolve_within


def test_password_encryption_roundtrip() -> None:
    token = encrypt_secret("safety-code-123")
    assert token
    assert token != "safety-code-123"
    assert decrypt_secret(token) == "safety-code-123"
    assert encrypt_secret("") is None
    assert decrypt_secret(None) is None


def test_mask_url_redacts_query_secrets() -> None:
    masked = mask_url("http://user:pass@10.0.0.5:8080/video?token=abc&x=1")
    assert "pass" not in masked
    assert "abc" not in masked
    assert "x=1" in masked


def test_prepared_camera_never_stores_plaintext_password() -> None:
    prepared = prepare_camera_source(
        brand="IMOU",
        ip_address="192.168.1.50",
        username="admin",
        password="secret-code",
    )
    assert "secret-code" not in prepared.base_url
    assert prepared.base_url == (
        "rtsp://192.168.1.50:554/cam/realmonitor?channel=1&subtype=1"
    )
    assert prepared.username == "admin"


def test_camera_display_and_runtime_url() -> None:
    camera = Camera(
        id=1,
        location_name="Gate",
        brand="TAPO",
        source_type="rtsp",
        ip_address="10.0.0.2",
        port=554,
        username="admin",
        password_encrypted=encrypt_secret("very-secret"),
        rtsp_url="rtsp://10.0.0.2:554/stream2",
        is_active=True,
    )
    displayed = display_camera_url(camera)
    assert "very-secret" not in displayed
    assert "******" in displayed
    runtime_url = resolve_camera_url(camera)
    assert "very-secret" in runtime_url
    assert runtime_url.startswith("rtsp://admin:")


def test_camera_password_keeps_significant_spaces() -> None:
    payload = CameraCreate(
        location_name="Gate",
        brand="IMOU",
        ip_address="10.0.0.2",
        username="  admin  ",
        password="  pass word  ",
    )
    assert payload.username == "admin"
    assert payload.password == "  pass word  "


def test_custom_url_merges_separate_credentials() -> None:
    prepared = prepare_camera_source(
        brand="CUSTOM",
        custom_rtsp_url="http://10.0.0.9:8080/video",
        username="phone",
        password="p@ss word",
    )
    assert prepared.source_type == "http"
    assert prepared.base_url == "http://10.0.0.9:8080/video"
    assert prepared.username == "phone"
    full = full_url_from_prepared(prepared)
    assert full == "http://phone:p%40ss%20word@10.0.0.9:8080/video"


def test_legacy_credentials_in_url_are_not_exposed() -> None:
    camera = Camera(
        id=2,
        location_name="Legacy",
        brand="CUSTOM",
        source_type="rtsp",
        rtsp_url="rtsp://legacy-user:legacy-pass@10.0.0.7:554/live",
        is_active=True,
    )
    displayed = display_camera_url(camera)
    assert "legacy-pass" not in displayed
    assert "******" in displayed
    assert "legacy-user" in displayed

    runtime_url = resolve_camera_url(camera)
    assert runtime_url == "rtsp://legacy-user:legacy-pass@10.0.0.7:554/live"


def test_resolve_within_blocks_traversal(tmp_path: Path) -> None:
    base = tmp_path / "uploads"
    base.mkdir()
    (base / "ok.jpg").write_bytes(b"x")

    assert resolve_within(base, "ok.jpg") == (base / "ok.jpg").resolve()
    with pytest.raises(ValueError):
        resolve_within(base, "../secret.txt")
    with pytest.raises(ValueError):
        resolve_within(base, str(tmp_path / "outside.txt"))
