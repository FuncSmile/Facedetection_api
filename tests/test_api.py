from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.database import SessionLocal
from app.main import app
from app.models import Camera, DetectionLog, FaceEmbedding, User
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


def test_user_with_filter_status_tag() -> None:
    """Users can be filtered by status_tag."""
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        resp = client.get("/api/users?status_tag=VIP", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 0


def test_camera_create_and_list() -> None:
    """Camera basic CRUD."""
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        created = client.post(
            "/api/cameras",
            headers=headers,
            json={
                "location_name": "Front Door",
                "brand": "CUSTOM",
                "custom_rtsp_url": "rtsp://example.com/stream",
                "is_active": False,
            },
        )
        assert created.status_code == 201
        camera_id = created.json()["id"]
        assert created.json()["location_name"] == "Front Door"

        listed = client.get("/api/cameras", headers=headers)
        assert listed.status_code == 200
        assert any(cam["id"] == camera_id for cam in listed.json()["items"])

        got = client.get(f"/api/cameras/{camera_id}", headers=headers)
        assert got.status_code == 200

        client.delete(f"/api/cameras/{camera_id}", headers=headers)


def test_logs_filter_by_event_type() -> None:
    """Detection logs support filtering by event_type."""
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        resp = client.get("/api/logs?event_type=UNKNOWN_ALERT", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 0


def test_stats_returns_valid_data() -> None:
    """Detection stats return valid response."""
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        resp = client.get("/api/logs/stats", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total_detections"] == 0


def test_user_patch_updates_profile() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        with SessionLocal() as db:
            user = User(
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
        assert body["status_tag"] == "VIP"
        assert body["additional_info"] == "Updated details"

        empty_patch = client.patch(f"/api/users/{user_id}", headers=headers, json={})
        assert empty_patch.status_code == 422
        invalid_metadata = client.patch(
            f"/api/users/{user_id}",
            headers=headers,
            json={"metadata_json": "{invalid"},
        )
        assert invalid_metadata.status_code == 422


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


def test_delete_user_cascades_properly() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        with SessionLocal() as db:
            user = User(name="Delete Subject", role_or_status="Umum")
            db.add(user)
            db.flush()
            embedding = FaceEmbedding(
                user_id=user.id,
                pose_label="front",
                embedding_json="[1.0, 0.0, 0.0, 0.0]",
            )
            db.add(embedding)
            db.commit()
            user_id = user.id
            embedding_id = embedding.id

        resp = client.delete(f"/api/users/{user_id}", headers=headers)
        assert resp.status_code == 204

        with SessionLocal() as db:
            assert db.get(User, user_id) is None
            assert db.get(FaceEmbedding, embedding_id) is None


def test_course_crud() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        # Create
        resp = client.post(
            "/api/courses",
            headers=headers,
            json={"name": "Pemrograman Web", "code": "PW-101"},
        )
        assert resp.status_code == 201
        course_id = resp.json()["id"]
        assert resp.json()["name"] == "Pemrograman Web"

        # List
        resp = client.get("/api/courses", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] >= 1

        # Get
        resp = client.get(f"/api/courses/{course_id}", headers=headers)
        assert resp.status_code == 200

        # Update
        resp = client.patch(
            f"/api/courses/{course_id}",
            headers=headers,
            json={"description": "Belajar HTML, CSS, JavaScript"},
        )
        assert resp.status_code == 200
        assert "HTML" in resp.json()["description"]


def test_learning_focus_crud() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        # Create course
        course = client.post(
            "/api/courses", headers=headers, json={"name": "Algoritma", "code": "ALG-101"}
        )
        course_id = course.json()["id"]

        # Create focus
        resp = client.post(
            f"/api/courses/{course_id}/focuses",
            headers=headers,
            json={
                "course_id": course_id,
                "name": "Memahami Sorting",
                "indicators": ["Mampu menjelaskan Bubble Sort", "Mampu implementasi Merge Sort"],
                "is_default": True,
            },
        )
        assert resp.status_code == 201
        focus_id = resp.json()["id"]

        # List
        resp = client.get(f"/api/courses/{course_id}/focuses", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 1

        # Update
        resp = client.patch(
            f"/api/courses/focuses/{focus_id}",
            headers=headers,
            json={"is_default": False},
        )
        assert resp.status_code == 200


def test_student_activity_crud() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}

        # Create user
        with SessionLocal() as db:
            user = User(name="Student Test", role_or_status="Siswa")
            db.add(user)
            db.commit()
            user_id = user.id

        # Create course
        course = client.post(
            "/api/courses", headers=headers, json={"name": "Matematika", "code": "MATH-101"}
        )
        course_id = course.json()["id"]

        # Create activity
        resp = client.post(
            "/api/activities",
            headers=headers,
            json={
                "user_id": user_id,
                "course_id": course_id,
                "topic": "Belajar Aljabar Linear",
                "attendance_status": "PRESENT",
                "length_of_study": "60 min",
                "learning_focus": ["Memahami matriks"],
                "common_assessment": {"score": 90, "grade": "A"},
                "teacher_name": "Bpk. Guru",
            },
        )
        assert resp.status_code == 201
        activity_id = resp.json()["id"]
        assert resp.json()["attendance_status"] == "PRESENT"

        # List
        resp = client.get(f"/api/activities?user_id={user_id}", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["total"] == 1

        # Get
        resp = client.get(f"/api/activities/{activity_id}", headers=headers)
        assert resp.status_code == 200

        # Update
        resp = client.patch(
            f"/api/activities/{activity_id}",
            headers=headers,
            json={"teacher_note": "Siswa sangat aktif."},
        )
        assert resp.status_code == 200


def test_duplicate_course_code_rejected() -> None:
    with TestClient(app) as client:
        headers = {"X-API-Key": "test-key"}
        resp = client.post(
            "/api/courses", headers=headers, json={"name": "Course A", "code": "C-001"}
        )
        assert resp.status_code == 201

        resp = client.post(
            "/api/courses", headers=headers, json={"name": "Course B", "code": "c-001"}
        )
        assert resp.status_code == 409