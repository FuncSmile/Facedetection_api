from __future__ import annotations

from datetime import datetime, timezone

from app.services.event_dispatcher import (
    EventDispatcher,
    WebhookEvent,
    _safe_url,
    build_event,
)


def test_build_event_creates_valid_payload() -> None:
    event = build_event(
        event_type="VERIFIED",
        organization_id=1,
        camera_id=3,
        location_name="Pintu Masuk",
        subject_name="Muhamad Fadli",
        subject_id=42,
        status_tag="ACTIVE",
        metadata_json='{"nim": "12345"}',
        confidence_score=0.87,
    )
    assert isinstance(event, WebhookEvent)
    assert event.event_type == "VERIFIED"
    assert event.organization_id == 1
    assert event.subject_name == "Muhamad Fadli"
    assert event.confidence_score == 0.87
    assert event.timestamp.endswith("Z")


def test_build_event_clamps_confidence() -> None:
    event = build_event(
        event_type="UNKNOWN_ALERT",
        organization_id=1,
        camera_id=1,
        location_name="Test",
        confidence_score=1.5,
    )
    assert event.confidence_score == 1.0

    event2 = build_event(
        event_type="UNKNOWN_ALERT",
        organization_id=1,
        camera_id=1,
        location_name="Test",
        confidence_score=-0.5,
    )
    assert event2.confidence_score == 0.0


def test_dispatcher_lifecycle() -> None:
    dispatcher = EventDispatcher(max_queue_size=10)
    dispatcher.start()
    # Should not raise even if URL is invalid (best-effort).
    event = build_event(
        event_type="VERIFIED",
        organization_id=1,
        camera_id=1,
        location_name="Test",
    )
    dispatcher.dispatch("http://invalid.local:9999/does-not-exist", event)
    dispatcher.shutdown()


def test_safe_url_hides_path_and_query_secrets() -> None:
    assert (
        _safe_url("https://hooks.example.com:8443/services/T000/B000/secret?token=abc")
        == "https://hooks.example.com:8443"
    )
    assert _safe_url("not a url") == "<invalid-url>"


def test_dispatcher_ignores_empty_url() -> None:
    dispatcher = EventDispatcher(max_queue_size=10)
    dispatcher.start()
    event = build_event(
        event_type="VERIFIED",
        organization_id=1,
        camera_id=1,
        location_name="Test",
    )
    # Should not raise or enqueue
    dispatcher.dispatch("", event)
    dispatcher.shutdown()
