from __future__ import annotations

import pytest

from app.services.rtsp_builder import (
    build_source,
    normalize_brand,
    source_type_from_brand,
)
from app.utils import inject_credentials, mask_url, split_url_credentials


def test_imou_url_uses_substream_and_encoded_credentials() -> None:
    url = build_source(
        "IMOU",
        ip_address="192.168.1.50",
        username="admin",
        password="p@ss:word",
        rtsp_subtype=1,
    )
    assert url == (
        "rtsp://admin:p%40ss%3Aword@192.168.1.50:554"
        "/cam/realmonitor?channel=1&subtype=1"
    )


def test_tapo_hikvision_dahua_templates() -> None:
    assert (
        build_source("TAPO", ip_address="10.0.0.2", username="u", password="p")
        == "rtsp://u:p@10.0.0.2:554/stream2"
    )
    assert (
        build_source("HIKVISION", ip_address="10.0.0.3", username="u", password="p")
        == "rtsp://u:p@10.0.0.3:554/Streaming/Channels/102"
    )
    assert build_source(
        "DAHUA", ip_address="10.0.0.4", username="u", password="p", rtsp_subtype=0
    ) == "rtsp://u:p@10.0.0.4:554/cam/realmonitor?channel=1&subtype=0"


def test_phone_camera_and_webcam_sources() -> None:
    assert (
        build_source("IP_WEBCAM", ip_address="192.168.1.70")
        == "http://192.168.1.70:8080/video"
    )
    assert (
        build_source("DROIDCAM", ip_address="192.168.1.70", port=4747)
        == "http://192.168.1.70:4747/video"
    )
    assert build_source("WEBCAM", device_index=0) == "device:0"
    assert build_source("WEBCAM", device_index=2) == "device:2"


def test_custom_url_validation() -> None:
    url = "http://192.168.1.60:8080/video"
    assert build_source("CUSTOM", custom_rtsp_url=url) == url
    with pytest.raises(ValueError):
        build_source("CUSTOM", custom_rtsp_url="file:///etc/passwd")
    with pytest.raises(ValueError):
        build_source("CUSTOM", custom_rtsp_url="rtsp://")


def test_brand_aliases() -> None:
    assert normalize_brand("TP-Link Tapo") == "TAPO"
    assert normalize_brand("hik") == "HIKVISION"
    assert normalize_brand("laptop") == "WEBCAM"
    assert source_type_from_brand("WEBCAM") == "webcam"
    assert source_type_from_brand("IP_WEBCAM") == "http"


def test_split_inject_and_mask_credentials() -> None:
    full = "rtsp://user:p%40ss@192.168.1.50:554/live?channel=1"
    base, username, password = split_url_credentials(full)
    assert base == "rtsp://192.168.1.50:554/live?channel=1"
    assert username == "user"
    assert password == "p@ss"

    rebuilt = inject_credentials(base, username, password)
    assert rebuilt == full
    masked = mask_url(rebuilt)
    assert "p%40ss" not in masked
    assert "******" in masked
    assert "user" in masked


def test_host_with_embedded_port_and_ipv6() -> None:
    assert (
        build_source("IMOU", ip_address="192.168.1.50:8554", username="u", password="p")
        == "rtsp://u:p@192.168.1.50:8554/cam/realmonitor?channel=1&subtype=1"
    )
    url = build_source("TAPO", ip_address="2001:db8::1", username="u", password="p")
    assert url.startswith("rtsp://u:p@[2001:db8::1]:554/stream2")
