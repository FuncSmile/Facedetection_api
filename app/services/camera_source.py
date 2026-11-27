"""Translate database camera records into safe capture URLs.

Passwords are stored encrypted and never included in API output. The URL saved
in ``cameras.rtsp_url`` is credential-free; credentials are injected only at the
moment a stream worker opens the camera.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from app.models import Camera
from app.security import decrypt_secret
from app.services.rtsp_builder import (
    build_source,
    is_webcam_source,
    source_type_from_brand,
    validate_media_url,
)
from app.utils import split_url_credentials


@dataclass(slots=True)
class PreparedCameraSource:
    source_type: str
    base_url: str
    ip_address: str | None
    port: int | None
    username: str | None
    password: str | None
    device_index: int | None


def prepare_camera_source(
    *,
    brand: str,
    source_type: str | None = None,
    ip_address: str | None = None,
    port: int | None = None,
    username: str | None = None,
    password: str | None = None,
    custom_rtsp_url: str | None = None,
    device_index: int | None = None,
    rtsp_subtype: int = 1,
) -> PreparedCameraSource:
    full_url = build_source(
        brand,
        ip_address=ip_address,
        username=username,
        password=password,
        custom_rtsp_url=custom_rtsp_url,
        port=port,
        device_index=device_index,
        rtsp_subtype=rtsp_subtype,
    )
    resolved_type = source_type or source_type_from_brand(brand)

    if is_webcam_source(full_url):
        index = int(full_url.split(":", 1)[1])
        return PreparedCameraSource(
            source_type="webcam",
            base_url=f"device:{index}",
            ip_address=None,
            port=None,
            username=None,
            password=None,
            device_index=index,
        )

    base_url, url_username, url_password = split_url_credentials(full_url)
    effective_username = url_username or (username.strip() if username else None)
    effective_password = url_password or (password if password else None)

    try:
        parsed = urlsplit(base_url)
        parsed_port = parsed.port
        parsed_scheme = parsed.scheme.lower()
    except ValueError:
        parsed_port = None
        parsed_scheme = ""

    if resolved_type not in {"rtsp", "http"}:
        resolved_type = "http" if parsed_scheme in {"http", "https"} else "rtsp"
    elif resolved_type == "rtsp" and parsed_scheme in {"http", "https"}:
        # CUSTOM cameras may point at an MJPEG/HTTP endpoint.
        resolved_type = "http"

    return PreparedCameraSource(
        source_type=resolved_type,
        base_url=base_url,
        ip_address=(ip_address or "").strip() or None,
        port=port or parsed_port,
        username=effective_username,
        password=effective_password,
        device_index=None,
    )


def full_url_from_prepared(prepared: PreparedCameraSource) -> str:
    if prepared.source_type == "webcam":
        return prepared.base_url
    from app.utils import inject_credentials

    return inject_credentials(prepared.base_url, prepared.username, prepared.password)


def resolve_camera_url(camera: Camera) -> str:
    """Full URL including decrypted credentials. Never expose this value."""
    if camera.source_type == "webcam":
        return f"device:{camera.device_index or 0}"

    password = decrypt_secret(camera.password_encrypted)
    raw_url = camera.rtsp_url
    if not raw_url:
        raise RuntimeError(f"Camera {camera.id} has no stream URL")

    # Defensive handling for legacy or manually edited rows that still carry
    # credentials in the URL. Stored credentials always win over URL ones.
    base_url, url_username, url_password = split_url_credentials(raw_url)

    # Defensive validation for legacy or manually edited rows.
    if not is_webcam_source(base_url):
        validate_media_url(base_url)

    from app.utils import inject_credentials

    return inject_credentials(
        base_url,
        camera.username or url_username,
        password or url_password,
    )


def display_camera_url(camera: Camera) -> str:
    """Masked URL safe for API responses and logs."""
    if camera.source_type == "webcam":
        return f"device:{camera.device_index or 0}"

    from app.utils import inject_credentials, mask_url

    # Strip credentials from legacy rows before adding the masked marker so a
    # plaintext password can never reach an API response or a log line.
    base, url_username, url_password = split_url_credentials(camera.rtsp_url)
    username = camera.username or url_username
    has_password = bool(camera.password_encrypted or url_password)

    if has_password:
        return mask_url(inject_credentials(base, username, "masked-password"))
    if username:
        return inject_credentials(base, username, None)
    return base
