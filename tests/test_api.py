from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.database import SessionLocal
from app.main import app
from app.models import Camera, DetectionLog, FaceEmbedding, Organization, User
from app.services.video_source import ProbeResult


def test_service_info_is_public() -> None:
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        body = response.json()
        assert body["api_prefix"] == "/api"
        assert body["version"]
        assert "organizations" in body["endpoints"]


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
        assert "organizations_total" in body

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


# ------------------------------------------------------------------
# Organization CRUD
# ------------------------------------------------------------------
def test_organization_crud() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        # Create
        resp = client.post(
            "/api/organizations",
            headers=headers,
            json={"name": "Coding Bee Sunter", "category": "EDUCATION"},
        )
        assert resp.status_code == 201
        org = resp.json()
        assert org["name"] == "Coding Bee Sunter"
        assert org["category"] == "EDUCATION"
        org_id = org["id"]

        # List
        resp = client.get("/api/organizations", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] >= 1

        # Get
        resp = client.get(f"/api/organizations/{org_id}", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["name"] == "Coding Bee Sunter"

        # Update
        resp = client.patch(
            f"/api/organizations/{org_id}",
            headers=headers,
            json={"name": "Coding Bee Kelapa Gading", "webhook_url": "https://hooks.example.com/alert"},
        )
        assert resp.status_code == 200
        assert resp.json()["name"] == "Coding Bee Kelapa Gading"
        assert resp.json()["webhook_url"] == "https://hooks.example.com/alert"

        # Filter by category
        resp = client.get("/api/organizations?category=EDUCATION", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] >= 1

        # Delete
        resp = client.delete(f"/api/organizations/{org_id}", headers=headers)
        assert resp.status_code == 204

        # Verify deletion
        resp = client.get(f"/api/organizations/{org_id}", headers=headers)
        assert resp.status_code == 404


def test_organization_invalid_category() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}
        resp = client.post(
            "/api/organizations",
            headers=headers,
            json={"name": "Bad Category", "category": "INVALID"},
        )
        assert resp.status_code == 422


def test_register_rejects_invalid_metadata_json() -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/api/users/register",
            headers={"X-API-Key": "test-key"},
            data={"name": "Invalid Metadata", "metadata_json": "{not-json"},
            files=[("files", ("face.jpg", b"not-an-image", "image/jpeg"))],
        )
        assert resp.status_code == 422
        assert "valid JSON" in resp.text


def test_user_with_organization_and_status_tag() -> None:
    """Users can be listed and filtered by organization_id and status_tag."""
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        # Users list supports organization_id and status_tag filters
        resp = client.get("/api/users?organization_id=999", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 0

        resp = client.get("/api/users?status_tag=VIP", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 0


def test_camera_with_organization_and_alert() -> None:
    """Camera create accepts organization_id and alert_on_unknown."""
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        # Create org first
        resp = client.post(
            "/api/organizations",
            headers=headers,
            json={"name": "Secure Office", "category": "SECURITY"},
        )
        assert resp.status_code == 201
        org_id = resp.json()["id"]

        # Cameras list supports organization_id filter
        resp = client.get(f"/api/cameras?organization_id={org_id}", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 0

        # Clean up
        client.delete(f"/api/organizations/{org_id}", headers=headers)


def test_logs_filter_by_organization_and_event_type() -> None:
    """Detection logs support filtering by organization_id and event_type."""
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        resp = client.get("/api/logs?organization_id=999", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 0

        resp = client.get("/api/logs?event_type=UNKNOWN_ALERT", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 0


def test_stats_filter_by_organization() -> None:
    """Detection stats support filtering by organization_id."""
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        resp = client.get("/api/logs/stats?organization_id=999", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total_detections"] == 0


def test_organization_rejects_invalid_webhook_url() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}
        for url in (
            "ftp://example.com/hook",
            "javascript:alert(1)",
            "https://user:password@example.com/hook",
            "not-a-url",
        ):
            resp = client.post(
                "/api/organizations",
                headers=headers,
                json={"name": "Invalid Hook", "webhook_url": url},
            )
            assert resp.status_code == 422, url


def test_organization_can_clear_webhook_url() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}
        resp = client.post(
            "/api/organizations",
            headers=headers,
            json={
                "name": "Webhook Tenant",
                "webhook_url": "https://hooks.example.com/alert",
            },
        )
        assert resp.status_code == 201
        org_id = resp.json()["id"]

        resp = client.patch(
            f"/api/organizations/{org_id}",
            headers=headers,
            json={"webhook_url": None},
        )
        assert resp.status_code == 200
        assert resp.json()["webhook_url"] is None

        client.delete(f"/api/organizations/{org_id}", headers=headers)


def test_security_organization_defaults_alert_on_unknown() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}
        resp = client.post(
            "/api/organizations",
            headers=headers,
            json={"name": "Security Tenant", "category": "SECURITY"},
        )
        assert resp.status_code == 201
        org_id = resp.json()["id"]

        base_camera = {
            "location_name": "Security Gate",
            "brand": "CUSTOM",
            "custom_rtsp_url": "rtsp://example.com/stream",
            "organization_id": org_id,
            "is_active": False,
        }
        created = client.post("/api/cameras", headers=headers, json=base_camera)
        assert created.status_code == 201
        assert created.json()["alert_on_unknown"] is True

        overridden = client.post(
            "/api/cameras",
            headers=headers,
            json={**base_camera, "location_name": "No Alert", "alert_on_unknown": False},
        )
        assert overridden.status_code == 201
        assert overridden.json()["alert_on_unknown"] is False

        client.delete(f"/api/cameras/{created.json()['id']}", headers=headers)
        client.delete(f"/api/cameras/{overridden.json()['id']}", headers=headers)
        client.delete(f"/api/organizations/{org_id}", headers=headers)


def test_delete_organization_removes_children() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}
        resp = client.post(
            "/api/organizations",
            headers=headers,
            json={"name": "Delete Cascade Tenant", "category": "GENERAL"},
        )
        assert resp.status_code == 201
        org_id = resp.json()["id"]

        with SessionLocal() as db:
            user = User(organization_id=org_id, name="Child Subject", role_or_status="Umum")
            db.add(user)
            db.flush()
            embedding = FaceEmbedding(
                user_id=user.id,
                pose_label="front",
                embedding_json="[1.0, 0.0, 0.0, 0.0]",
            )
            camera = Camera(
                organization_id=org_id,
                location_name="Child Camera",
                brand="CUSTOM",
                source_type="rtsp",
                rtsp_url="rtsp://example.com/stream",
                is_active=False,
            )
            db.add_all([embedding, camera])
            db.flush()
            log = DetectionLog(
                organization_id=org_id,
                user_id=user.id,
                camera_id=camera.id,
                event_type="VERIFIED",
                confidence_score=0.9,
                is_known=True,
            )
            db.add(log)
            db.commit()
            user_id, camera_id, embedding_id, log_id = (
                user.id,
                camera.id,
                embedding.id,
                log.id,
            )

        resp = client.delete(f"/api/organizations/{org_id}", headers=headers)
        assert resp.status_code == 204

        with SessionLocal() as db:
            assert db.get(Organization, org_id) is None
            assert db.get(User, user_id) is None
            assert db.get(Camera, camera_id) is None
            assert db.get(FaceEmbedding, embedding_id) is None
            assert db.get(DetectionLog, log_id) is None
            assert (
                db.scalar(
                    select(func.count(DetectionLog.id)).where(
                        DetectionLog.organization_id == org_id
                    )
                )
                == 0
            )
