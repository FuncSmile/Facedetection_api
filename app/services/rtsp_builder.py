"""Build camera stream URLs for common CCTV brands and phone IP-camera apps.

Supported brands:
    IMOU, TAPO, HIKVISION, DAHUA        -> RTSP templates
    CUSTOM, HTTP                        -> user supplied URL
    IP_WEBCAM                           -> Android "IP Webcam" style MJPEG
    DROIDCAM                            -> DroidCam MJPEG
    WEBCAM                              -> local laptop/PC camera (device index)
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import quote, urlsplit, urlunsplit

BRAND_ALIASES = {
    "IMOU": "IMOU",
    "TAPO": "TAPO",
    "TP_LINK": "TAPO",
    "TPLINK": "TAPO",
    "TP_LINK_TAPO": "TAPO",
    "HIKVISION": "HIKVISION",
    "HIK": "HIKVISION",
    "DAHUA": "DAHUA",
    "CUSTOM": "CUSTOM",
    "HTTP": "HTTP",
    "WEBCAM": "WEBCAM",
    "LAPTOP": "WEBCAM",
    "LOCAL": "WEBCAM",
    "IP_WEBCAM": "IP_WEBCAM",
    "IPWEBCAM": "IP_WEBCAM",
    "DROIDCAM": "DROIDCAM",
    "DROID_CAM": "DROIDCAM",
}

SUPPORTED_BRANDS = tuple(sorted(set(BRAND_ALIASES.values())))
_MEDIA_SCHEMES = {"rtsp", "rtsps", "http", "https"}
_HOSTNAME_RE = re.compile(r"^(?=.{1,253}$)([A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?)$")


def normalize_brand(value: str | None) -> str:
    raw = (value or "CUSTOM").strip().upper()
    key = re.sub(r"[\s-]+", "_", raw)
    canonical = BRAND_ALIASES.get(key)
    if not canonical:
        raise ValueError(
            f"Unsupported camera brand '{value}'. Supported: {', '.join(SUPPORTED_BRANDS)}"
        )
    return canonical


def source_type_from_brand(brand: str) -> str:
    canonical = normalize_brand(brand)
    if canonical == "WEBCAM":
        return "webcam"
    if canonical in {"IP_WEBCAM", "DROIDCAM", "HTTP"}:
        return "http"
    return "rtsp"


def is_webcam_source(source: str) -> bool:
    return source.startswith("device:")


def _normalize_host(ip_address: str | None, port: int | None) -> tuple[str, int | None]:
    if not ip_address or not ip_address.strip():
        raise ValueError("ip_address is required")

    value = ip_address.strip()
    if any(char.isspace() for char in value):
        raise ValueError("ip_address must not contain spaces")

    if "://" in value:
        parts = urlsplit(value)
        value = parts.hostname or ""
        if parts.port and port is None:
            port = parts.port

    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]

    try:
        address = ipaddress.ip_address(value)
        host = str(address)
        if address.version == 6:
            host = f"[{host}]"
        return host, port
    except ValueError:
        pass

    # Accept "host:port" (not IPv6) as a convenience.
    if value.count(":") == 1:
        host_part, port_part = value.rsplit(":", 1)
        if port_part.isdigit():
            value = host_part
            if port is None:
                port = int(port_part)

    if not _HOSTNAME_RE.match(value):
        raise ValueError(
            "ip_address must be an IPv4/IPv6 address or a hostname (without a path or credentials)"
        )
    return value, port


def _userinfo(username: str | None, password: str | None) -> str:
    if not username and not password:
        return ""
    # Most CCTV cameras use "admin" when only a password/safety code is supplied.
    effective_username = username or "admin"
    encoded_user = quote(effective_username, safe="")
    if password:
        return f"{encoded_user}:{quote(password, safe='')}@"
    return f"{encoded_user}@"


def validate_media_url(url: str) -> str:
    if not url or not url.strip():
        raise ValueError("custom_rtsp_url is required")
    value = url.strip()
    if any(char in value for char in ("\r", "\n", "\x00")):
        raise ValueError("custom_rtsp_url contains invalid control characters")

    try:
        parts = urlsplit(value)
        host = parts.hostname
        _ = parts.port
    except ValueError as exc:
        raise ValueError("custom_rtsp_url is not a valid URL (invalid host or port)") from exc

    if parts.scheme.lower() not in _MEDIA_SCHEMES:
        raise ValueError("custom_rtsp_url must start with rtsp://, rtsps://, http://, or https://")
    if not host:
        raise ValueError("custom_rtsp_url must include a host")
    return value


def build_source(
    brand: str,
    *,
    ip_address: str | None = None,
    username: str | None = None,
    password: str | None = None,
    custom_rtsp_url: str | None = None,
    port: int | None = None,
    device_index: int | None = None,
    rtsp_subtype: int = 1,
) -> str:
    """Assemble a capture URL. Credentials are URL-encoded correctly."""
    canonical = normalize_brand(brand)

    if canonical == "WEBCAM":
        index = 0 if device_index is None else int(device_index)
        if not 0 <= index <= 32:
            raise ValueError("device_index must be between 0 and 32")
        return f"device:{index}"

    if canonical in {"CUSTOM", "HTTP"}:
        url = validate_media_url(custom_rtsp_url or "")
        if canonical == "HTTP" and urlsplit(url).scheme.lower() not in {"http", "https"}:
            raise ValueError("HTTP cameras must use an http:// or https:// URL")
        return url

    host, port = _normalize_host(ip_address, port)

    if canonical in {"IP_WEBCAM", "DROIDCAM"}:
        default_port = 8080 if canonical == "IP_WEBCAM" else 4747
        return f"http://{host}:{port or default_port}/video"

    userinfo = _userinfo(username, password)
    base_port = port or 554
    subtype = 1 if rtsp_subtype not in (0, 1) else rtsp_subtype

    if canonical == "IMOU":
        path = f"/cam/realmonitor?channel=1&subtype={subtype}"
    elif canonical == "TAPO":
        path = "/stream2"
    elif canonical == "HIKVISION":
        path = "/Streaming/Channels/102" if subtype == 1 else "/Streaming/Channels/101"
    elif canonical == "DAHUA":
        path = f"/cam/realmonitor?channel=1&subtype={subtype}"
    else:  # pragma: no cover - normalize_brand already guards this
        raise ValueError(f"Unsupported camera brand: {canonical}")

    return urlunsplit(("rtsp", f"{userinfo}{host}:{base_port}", path, "", ""))
