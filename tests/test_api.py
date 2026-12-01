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


def test_user_patch_updates_profile_without_moving_tenant() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}
        organization = client.post(
            "/api/organizations",
            headers=headers,
            json={"name": "Profile Update Tenant"},
        )
        assert organization.status_code == 201
        organization_id = organization.json()["id"]

        with SessionLocal() as db:
            user = User(
                organization_id=organization_id,
                name="Original Name",
                role_or_status="Staff",
                status_tag="REGISTERED",
                metadata_json="{}",
            )
            db.add(user)
            db.commit()
            user_id = user.id

        response = client.patch(
            f"/api/users/{user_id}",
            headers=headers,
            json={
                "name": "Updated Name",
                "role_or_status": "Manager",
                "status_tag": "vip",
                "additional_info": "Updated details",
                "metadata_json": '{"department":"Ops"}',
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["name"] == "Updated Name"
        assert body["organization_id"] == organization_id
        assert body["status_tag"] == "VIP"
        assert body["additional_info"] == "Updated details"
        assert body["metadata_json"] == '{"department":"Ops"}'

        empty_patch = client.patch(f"/api/users/{user_id}", headers=headers, json={})
        assert empty_patch.status_code == 422
        invalid_metadata = client.patch(
            f"/api/users/{user_id}",
            headers=headers,
            json={"metadata_json": "{invalid"},
        )
        assert invalid_metadata.status_code == 422

        client.delete(f"/api/organizations/{organization_id}", headers=headers)


def test_camera_patch_updates_configuration_without_exposing_credentials() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}
        created = client.post(
            "/api/cameras",
            headers=headers,
            json={
                "location_name": "Old Camera Name",
                "brand": "CUSTOM",
                "custom_rtsp_url": "rtsp://camera.example.com/old",
                "is_active": False,
            },
        )
        assert created.status_code == 201
        camera_id = created.json()["id"]

        response = client.patch(
            f"/api/cameras/{camera_id}",
            headers=headers,
            json={
                "location_name": "Updated Camera Name",
                "custom_rtsp_url": "rtsp://operator:secret@example.com/new",
                "alert_on_unknown": True,
                "is_active": False,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["location_name"] == "Updated Camera Name"
        assert body["custom_rtsp_url"] == "rtsp://example.com/new"
        assert "secret" not in body["display_url"]
        assert body["alert_on_unknown"] is True
        assert body["is_active"] is False

        with SessionLocal() as db:
            camera = db.get(Camera, camera_id)
            assert camera is not None
            assert camera.rtsp_url == "rtsp://example.com/new"
            assert camera.password_encrypted is not None
            assert "secret" not in camera.password_encrypted

        invalid = client.patch(
            f"/api/cameras/{camera_id}",
            headers=headers,
            json={"custom_rtsp_url": "file://invalid"},
        )
        assert invalid.status_code == 422
        client.delete(f"/api/cameras/{camera_id}", headers=headers)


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


def test_tenant_keys_isolate_camera_and_detection_data() -> None:
    with TestClient(app) as client:
        admin_headers = {"X-API-Key": "test-key"}
        organizations = []
        tenant_headers = []
        for name in ("Isolation Tenant A", "Isolation Tenant B"):
            created = client.post(
                "/api/organizations",
                headers=admin_headers,
                json={"name": name, "category": "GENERAL"},
            )
            assert created.status_code == 201
            org_id = created.json()["id"]
            organizations.append(org_id)

            key_response = client.post(
                f"/api/organizations/{org_id}/api-key",
                headers=admin_headers,
            )
            assert key_response.status_code == 200
            tenant_headers.append({"X-API-Key": key_response.json()["api_key"]})

        with SessionLocal() as db:
            users = [
                User(organization_id=org_id, name=f"Subject {index}", role_or_status="Staff")
                for index, org_id in enumerate(organizations)
            ]
            cameras = [
                Camera(
                    organization_id=org_id,
                    location_name=f"Camera {index}",
                    brand="CUSTOM",
                    source_type="rtsp",
                    rtsp_url="rtsp://example.com/stream",
                    is_active=False,
                )
                for index, org_id in enumerate(organizations)
            ]
            db.add_all([*users, *cameras])
            db.flush()
            logs = [
                DetectionLog(
                    organization_id=org_id,
                    user_id=users[index].id,
                    camera_id=cameras[index].id,
                    event_type="VERIFIED",
                    confidence_score=0.9,
                    is_known=True,
                    snapshot_path=f"snapshots/camera_{cameras[index].id}/face.jpg",
                )
                for index, org_id in enumerate(organizations)
            ]
            db.add_all(logs)
            db.commit()
            camera_ids = [camera.id for camera in cameras]
            log_ids = [log.id for log in logs]

        tenant_a, tenant_b = tenant_headers
        tenant_a_org, tenant_b_org = organizations

        tenant_health = client.get("/api/health", headers=tenant_a)
        assert tenant_health.status_code == 200
        assert tenant_health.json()["cameras_total"] == 1
        assert tenant_health.json()["organizations_total"] == 1
        assert tenant_health.json()["users_cached"] == 0
        assert tenant_health.json()["embeddings_cached"] == 0

        camera_list = client.get("/api/cameras", headers=tenant_a)
        assert camera_list.status_code == 200
        assert {item["id"] for item in camera_list.json()["items"]} == {camera_ids[0]}

        logs_list = client.get("/api/logs", headers=tenant_a)
        assert logs_list.status_code == 200
        assert {item["id"] for item in logs_list.json()["items"]} == {log_ids[0]}
        assert logs_list.json()["items"][0]["user_name"] == "Subject 0"

        stats = client.get("/api/logs/stats", headers=tenant_a)
        assert stats.status_code == 200
        assert stats.json()["total_detections"] == 1
        assert [item["user_id"] for item in stats.json()["top_users"]] == [
            users[0].id
        ]

        for path in (
            f"/api/cameras/{camera_ids[1]}",
            f"/api/cameras/{camera_ids[1]}/stream",
            f"/api/cameras/{camera_ids[1]}/snapshot",
            f"/api/logs/{log_ids[1]}/snapshot",
        ):
            response = client.get(path, headers=tenant_a)
            assert response.status_code == 404, path

        assert client.patch(
            f"/api/cameras/{camera_ids[1]}/toggle", headers=tenant_a, json={"is_active": True}
        ).status_code == 404
        assert client.patch(
            f"/api/users/{users[1].id}",
            headers=tenant_a,
            json={"name": "Cross-tenant edit"},
        ).status_code == 404
        assert client.patch(
            f"/api/cameras/{camera_ids[1]}",
            headers=tenant_a,
            json={"location_name": "Cross-tenant edit"},
        ).status_code == 404
        assert client.patch(
            f"/api/organizations/{tenant_b_org}",
            headers=tenant_a,
            json={"name": "Cross-tenant edit"},
        ).status_code == 404
        own_user_edit = client.patch(
            f"/api/users/{users[0].id}",
            headers=tenant_a,
            json={"name": "Tenant A edited subject"},
        )
        assert own_user_edit.status_code == 200
        assert own_user_edit.json()["organization_id"] == tenant_a_org
        own_camera_edit = client.patch(
            f"/api/cameras/{camera_ids[0]}",
            headers=tenant_a,
            json={"location_name": "Tenant A edited camera"},
        )
        assert own_camera_edit.status_code == 200
        assert own_camera_edit.json()["organization_id"] == tenant_a_org
        assert client.post(
            f"/api/cameras/{camera_ids[1]}/restart", headers=tenant_a
        ).status_code == 404
        assert client.delete(
            f"/api/cameras/{camera_ids[1]}", headers=tenant_a
        ).status_code == 404
        assert client.get(
            f"/api/cameras?organization_id={tenant_b_org}", headers=tenant_a
        ).status_code == 403
        assert client.get(
            f"/api/logs?organization_id={tenant_b_org}", headers=tenant_a
        ).status_code == 403
        assert client.get(
            f"/api/logs/stats?organization_id={tenant_b_org}", headers=tenant_a
        ).status_code == 403

        cross_tenant_camera = client.post(
            "/api/cameras",
            headers=tenant_a,
            json={
                "organization_id": tenant_b_org,
                "location_name": "Spoofed camera",
                "brand": "CUSTOM",
                "custom_rtsp_url": "rtsp://example.com/stream",
                "is_active": False,
            },
        )
        assert cross_tenant_camera.status_code == 403

        own_camera = client.post(
            "/api/cameras",
            headers=tenant_a,
            json={
                "location_name": "Tenant A new camera",
                "brand": "CUSTOM",
                "custom_rtsp_url": "rtsp://example.com/stream",
                "is_active": False,
            },
        )
        assert own_camera.status_code == 201
        assert own_camera.json()["organization_id"] == tenant_a_org

        tenant_b_logs = client.get("/api/logs", headers=tenant_b)
        assert {item["id"] for item in tenant_b_logs.json()["items"]} == {log_ids[1]}

        client.delete(f"/api/organizations/{tenant_a_org}", headers=admin_headers)
        client.delete(f"/api/organizations/{tenant_b_org}", headers=admin_headers)
