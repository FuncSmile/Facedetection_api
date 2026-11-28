from __future__ import annotations

from app.workers.stream_manager import resolve_event_type


def test_verified_for_known_active_user() -> None:
    result = resolve_event_type(
        is_known=True, status_tag="ACTIVE", alert_on_unknown=False,
    )
    assert result == "VERIFIED"


def test_blacklist_alert_for_blacklisted_user() -> None:
    result = resolve_event_type(
        is_known=True, status_tag="BLACKLIST", alert_on_unknown=False,
    )
    assert result == "BLACKLIST_ALERT"


def test_unknown_alert_when_camera_has_alert_on_unknown() -> None:
    result = resolve_event_type(
        is_known=False, status_tag=None, alert_on_unknown=True,
    )
    assert result == "UNKNOWN_ALERT"


def test_verified_for_unknown_without_alert_flag() -> None:
    result = resolve_event_type(
        is_known=False, status_tag=None, alert_on_unknown=False,
    )
    assert result == "VERIFIED"


def test_blacklist_case_insensitive() -> None:
    result = resolve_event_type(
        is_known=True, status_tag="blacklist", alert_on_unknown=True,
    )
    assert result == "BLACKLIST_ALERT"


def test_verified_for_known_vip() -> None:
    result = resolve_event_type(
        is_known=True, status_tag="VIP", alert_on_unknown=True,
    )
    assert result == "VERIFIED"
