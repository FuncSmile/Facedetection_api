from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app
from app.services.video_source import ProbeResult


def test_service_info_is_public() -> None:
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        body = response.json()
        assert body["api_prefix"] == "/api"
        assert body["version"]


def test_protected_endpoint_rejects_missing_key() -> None:
    with TestClient(app) as client:
        response = client.get("/api/users")
        assert response.status_code == 401
        assert "API key" in response.json()["detail"]


def test_protected_endpoint_accepts_header_and_bearer() -> None:
    with TestClient(app) as client:
        header_response = client.get("/api/users", headers={"X-API-Key": "test-key"})
        assert header_response.status_code == 200
        assert header_response.json()["items"] == []

        bearer_response = client.get(
            "/api/users", headers={"Authorization": "Bearer test-key"}
        )
        assert bearer_response.status_code == 200


def test_health_and_brands() -> None:
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["database"] == "ok"
        assert body["api_key_enabled"] is True

        root_health = client.get("/health")
        assert root_health.status_code == 200

        brands = client.get("/api/cameras/brands", headers={"X-API-Key": "test-key"})
        assert brands.status_code == 200
        brand_names = {item["brand"] for item in brands.json()["items"]}
        assert {"WEBCAM", "IP_WEBCAM", "IMOU", "TAPO", "CUSTOM"} <= brand_names


def test_camera_validation_requires_source_fields() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/cameras",
            headers={"X-API-Key": "test-key"},
            json={"location_name": "Front door", "brand": "IMOU"},
        )
        assert response.status_code == 422


def test_test_connection_injects_separate_credentials(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def fake_probe(source: str, timeout_ms: int = 5000) -> ProbeResult:
        captured["source"] = source
        return ProbeResult(success=True, message="Connected successfully.", latency_ms=1.0)

    monkeypatch.setattr("app.api.cameras.probe_source", fake_probe)

    with TestClient(app) as client:
        response = client.post(
            "/api/cameras/test-connection",
            headers={"X-API-Key": "test-key"},
            json={
                "brand": "CUSTOM",
                "custom_rtsp_url": "http://10.1.2.3:8080/video",
                "username": "phone",
                "password": "p@ss word",
                "timeout_seconds": 5,
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert captured["source"] == "http://phone:p%40ss%20word@10.1.2.3:8080/video"
    assert "p%40ss" not in body["resolved_url"]
    assert "******" in body["resolved_url"]
