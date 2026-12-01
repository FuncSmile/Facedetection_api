"""Pydantic request/response models (OpenAPI-friendly and integration friendly).

Multi-tenant additions
----------------------
* ``Organization*`` schemas for the new ``organizations`` endpoint.
* ``organization_id``, ``status_tag``, ``metadata_json`` added to user schemas.
* ``organization_id``, ``alert_on_unknown`` added to camera schemas.
* ``organization_id``, ``event_type`` added to detection log schemas.

All new fields are **optional** so that clients that have not yet upgraded
continue to work without changes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.services.rtsp_builder import normalize_brand, source_type_from_brand


def _serialize_utc(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


UtcDateTime = Annotated[
    datetime,
    PlainSerializer(_serialize_utc, return_type=str, when_used="json"),
]

SourceType = Literal["rtsp", "http", "webcam"]
CameraStatus = Literal["starting", "online", "reconnecting", "stopped", "error"]
OrgCategory = Literal["EDUCATION", "BUSINESS", "SECURITY", "GENERAL"]
EventType = Literal["VERIFIED", "UNKNOWN_ALERT", "BLACKLIST_ALERT"]
UserStatusTag = Literal["REGISTERED", "ACTIVE", "VIP", "BLACKLIST", "VISITOR"]


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _validate_webhook_url(value: str | None) -> str | None:
    """Reject non-HTTP(S) webhook targets and embedded credentials."""
    if value is None:
        return None
    candidate = value.strip()
    if not candidate:
        return None

    try:
        parsed = urlsplit(candidate)
    except ValueError as exc:
        raise ValueError("webhook_url is not a valid URL") from exc

    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("webhook_url must be a valid http:// or https:// URL")
    if parsed.username or parsed.password:
        raise ValueError("webhook_url must not contain embedded credentials")
    return candidate


# ---------------------------------------------------------------------------
# Organizations
# ---------------------------------------------------------------------------
class OrganizationCreate(ApiModel):
    name: str = Field(min_length=1, max_length=120)
    category: OrgCategory = "GENERAL"
    webhook_url: str | None = Field(default=None, max_length=2000)

    @field_validator("webhook_url")
    @classmethod
    def _check_webhook_url(cls, value: str | None) -> str | None:
        return _validate_webhook_url(value)


class OrganizationUpdate(ApiModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    category: OrgCategory | None = None
    webhook_url: str | None = Field(default=None, max_length=2000)

    @field_validator("webhook_url")
    @classmethod
    def _check_webhook_url(cls, value: str | None) -> str | None:
        return _validate_webhook_url(value)


class OrganizationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    category: str
    webhook_url: str | None = None
    user_count: int = 0
    camera_count: int = 0
    api_key_set: bool = False
    api_key_hint: str | None = None
    created_at: UtcDateTime


class OrganizationDetailOut(OrganizationOut):
    pass


class OrganizationApiKeyOut(BaseModel):
    """Returned once when a tenant key is generated or rotated."""

    organization_id: int
    api_key: str
    api_key_hint: str
    message: str = (
        "Store this key now. It will not be shown again; only its hash is saved."
    )


class OrganizationListResponse(BaseModel):
    items: list[OrganizationOut]
    total: int
    skip: int
    limit: int


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------
class EmbeddingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    pose_label: str
    image_url: str | None = None
    created_at: UtcDateTime


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    organization_id: int | None = None
    name: str
    role_or_status: str
    status_tag: str = "REGISTERED"
    additional_info: str | None = None
    metadata_json: str | None = None
    embedding_count: int = 0
    created_at: UtcDateTime


class UserDetailOut(UserOut):
    embeddings: list[EmbeddingOut] = Field(default_factory=list)


class UserUpdate(ApiModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    role_or_status: str | None = Field(default=None, min_length=1, max_length=80)
    status_tag: UserStatusTag | None = None
    additional_info: str | None = Field(default=None, max_length=2000)
    metadata_json: str | None = Field(default=None, max_length=5000)

    @field_validator("status_tag", mode="before")
    @classmethod
    def _canonical_status_tag(cls, value: str | None) -> str | None:
        return value.strip().upper() if isinstance(value, str) else value


class UserListResponse(BaseModel):
    items: list[UserOut]
    total: int
    skip: int
    limit: int


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------
class CameraConnectionInput(ApiModel):
    brand: str = Field(default="CUSTOM", max_length=32)
    source_type: SourceType | None = None
    ip_address: str | None = Field(default=None, max_length=255)
    port: int | None = Field(default=None, ge=1, le=65535)
    username: str | None = Field(default=None, max_length=128)
    # Passwords may legitimately contain leading/trailing spaces, so this
    # field opts out of the global str_strip_whitespace setting.
    password: (
        Annotated[str, StringConstraints(strip_whitespace=False, max_length=256)] | None
    ) = Field(default=None, repr=False)
    custom_rtsp_url: str | None = Field(default=None, max_length=2000)
    device_index: int | None = Field(default=None, ge=0, le=32)
    rtsp_subtype: int = Field(default=1, ge=0, le=1)

    @field_validator("brand")
    @classmethod
    def _canonical_brand(cls, value: str) -> str:
        return normalize_brand(value)

    @model_validator(mode="after")
    def _validate_connection_fields(self) -> "CameraConnectionInput":
        if self.brand == "WEBCAM":
            if self.source_type not in (None, "webcam"):
                raise ValueError("WEBCAM sources must use source_type='webcam'")
            self.source_type = "webcam"
            if self.device_index is None:
                self.device_index = 0
            return self

        self.source_type = self.source_type or source_type_from_brand(self.brand)  # type: ignore[assignment]

        if self.brand in {"CUSTOM", "HTTP"}:
            if not self.custom_rtsp_url:
                raise ValueError(f"{self.brand} requires custom_rtsp_url")
            return self

        if not self.ip_address:
            raise ValueError(f"{self.brand} requires ip_address")

        return self


class CameraCreate(CameraConnectionInput):
    location_name: str = Field(min_length=1, max_length=120)
    organization_id: int | None = Field(default=None, ge=1)
    alert_on_unknown: bool = False
    is_active: bool = True
    verify_connection: bool = False


class CameraUpdate(ApiModel):
    location_name: str | None = Field(default=None, min_length=1, max_length=120)
    brand: str | None = Field(default=None, max_length=32)
    source_type: SourceType | None = None
    ip_address: str | None = Field(default=None, max_length=255)
    port: int | None = Field(default=None, ge=1, le=65535)
    username: str | None = Field(default=None, max_length=128)
    password: (
        Annotated[str, StringConstraints(strip_whitespace=False, max_length=256)] | None
    ) = Field(default=None, repr=False)
    custom_rtsp_url: str | None = Field(default=None, max_length=2000)
    device_index: int | None = Field(default=None, ge=0, le=32)
    rtsp_subtype: int | None = Field(default=None, ge=0, le=1)
    alert_on_unknown: bool | None = None
    is_active: bool | None = None
    verify_connection: bool = False

    @field_validator("brand")
    @classmethod
    def _canonical_brand(cls, value: str | None) -> str | None:
        return normalize_brand(value) if value is not None else None


class CameraTestRequest(CameraConnectionInput):
    timeout_seconds: float = Field(default=5.0, ge=1.0, le=30.0)


class CameraTestResponse(BaseModel):
    success: bool
    message: str
    resolved_url: str
    latency_ms: float | None = None
    width: int | None = None
    height: int | None = None
    preview_base64: str | None = None
    preview_mime: str = "image/jpeg"


class CameraToggleRequest(ApiModel):
    is_active: bool | None = None


class CameraOut(BaseModel):
    id: int
    organization_id: int | None = None
    location_name: str
    brand: str
    source_type: SourceType
    ip_address: str | None = None
    port: int | None = None
    username: str | None = None
    device_index: int | None = None
    custom_rtsp_url: str | None = None
    rtsp_subtype: int = 1
    alert_on_unknown: bool = False
    is_active: bool
    is_webcam: bool = False
    display_url: str
    created_at: UtcDateTime
    status: CameraStatus = "stopped"
    ai_status: str = "unknown"
    ai_error: str | None = None
    last_frame_at: UtcDateTime | None = None
    last_error: str | None = None
    fps: float = 0.0
    reconnects: int = 0
    detected_faces: int = 0
    stream_url: str
    snapshot_url: str


class CameraListResponse(BaseModel):
    items: list[CameraOut]
    total: int


class BrandInfo(BaseModel):
    brand: str
    source_type: SourceType
    required_fields: list[str]
    example: str


class BrandListResponse(BaseModel):
    items: list[BrandInfo]
    notes: list[str]


# ---------------------------------------------------------------------------
# Detection logs
# ---------------------------------------------------------------------------
class DetectionLogOut(BaseModel):
    id: int
    organization_id: int | None = None
    user_id: int | None = None
    user_name: str | None = None
    camera_id: int
    camera_location: str | None = None
    event_type: str = "VERIFIED"
    confidence_score: float
    is_known: bool
    snapshot_url: str | None = None
    detected_at: UtcDateTime


class DetectionLogListResponse(BaseModel):
    items: list[DetectionLogOut]
    total: int
    skip: int
    limit: int


class CameraStat(BaseModel):
    camera_id: int
    location_name: str
    detections: int
    unique_users: int


class UserStat(BaseModel):
    user_id: int
    name: str
    detections: int


class DetectionStatsResponse(BaseModel):
    period_hours: int
    since: UtcDateTime
    total_detections: int
    known_detections: int
    unknown_detections: int
    unique_users: int
    detections_by_camera: list[CameraStat]
    top_users: list[UserStat]


# ---------------------------------------------------------------------------
# Health / info
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app: str
    version: str
    environment: str
    database: str
    face_engine: str
    face_engine_error: str | None = None
    embeddings_cached: int
    users_cached: int
    similarity_threshold: float
    api_key_enabled: bool
    cameras_total: int
    cameras_online: int
    cameras_reconnecting: int
    organizations_total: int = 0
    time: UtcDateTime


class ApiInfoResponse(BaseModel):
    name: str
    version: str
    environment: str
    docs_url: str | None = None
    openapi_url: str | None = None
    api_prefix: str
    authentication: str
    endpoints: dict[str, str]
