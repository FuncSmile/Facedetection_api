"""Pydantic request/response models (OpenAPI-friendly and integration friendly)."""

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
EventType = Literal["VERIFIED", "UNKNOWN_ALERT", "BLACKLIST_ALERT"]
UserStatusTag = Literal["REGISTERED", "ACTIVE", "VIP", "BLACKLIST", "VISITOR"]
AttendanceStatus = Literal["PRESENT", "LATE", "ABSENT", "EXCUSED"]
StudyDuration = Literal["< 30 min", "30 min", "45 min", "60 min", "90 min", "> 90 min"]


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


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
# Courses (Coding Bee)
# ---------------------------------------------------------------------------
class CourseCreate(ApiModel):
    name: str = Field(min_length=1, max_length=200)
    code: str = Field(min_length=1, max_length=50)
    description: str | None = Field(default=None, max_length=2000)


class CourseUpdate(ApiModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    code: str | None = Field(default=None, min_length=1, max_length=50)
    description: str | None = Field(default=None, max_length=2000)


class CourseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    code: str
    description: str | None = None
    created_at: UtcDateTime


class CourseListResponse(BaseModel):
    items: list[CourseOut]
    total: int


# ---------------------------------------------------------------------------
# Learning Focus (Coding Bee)
# ---------------------------------------------------------------------------
class LearningFocusCreate(ApiModel):
    course_id: int = Field(ge=1)
    name: str = Field(min_length=1, max_length=200)
    indicators: list[str] | None = Field(default=None, description="Array of indicator strings")
    is_default: bool = False


class LearningFocusUpdate(ApiModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    indicators: list[str] | None = None
    is_default: bool | None = None


class LearningFocusOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    course_id: int
    course_name: str | None = None
    name: str
    indicators: list[str] | None = None
    is_default: bool = False
    created_at: UtcDateTime


class LearningFocusListResponse(BaseModel):
    items: list[LearningFocusOut]
    total: int


# ---------------------------------------------------------------------------
# Student Activity (Coding Bee)
# ---------------------------------------------------------------------------
class StudentActivityCreate(ApiModel):
    user_id: int = Field(ge=1)
    course_id: int = Field(ge=1)
    topic: str = Field(min_length=1, max_length=300)
    activity_date: datetime | None = None
    attendance_status: AttendanceStatus = "PRESENT"
    length_of_study: StudyDuration = "60 min"
    activity_description: str | None = Field(default=None, max_length=5000)
    material_url: str | None = Field(default=None, max_length=2000)
    project_url: str | None = Field(default=None, max_length=2000)
    learning_focus: list[str] | None = None
    common_assessment: dict | None = None
    dynamic_assessment: dict | None = None
    optional_assessment: dict | None = None
    teacher_name: str = Field(default="", max_length=120)
    teacher_note: str | None = Field(default=None, max_length=5000)


class StudentActivityUpdate(ApiModel):
    topic: str | None = Field(default=None, min_length=1, max_length=300)
    activity_date: datetime | None = None
    attendance_status: AttendanceStatus | None = None
    length_of_study: StudyDuration | None = None
    activity_description: str | None = Field(default=None, max_length=5000)
    material_url: str | None = Field(default=None, max_length=2000)
    project_url: str | None = Field(default=None, max_length=2000)
    learning_focus: list[str] | None = None
    common_assessment: dict | None = None
    dynamic_assessment: dict | None = None
    optional_assessment: dict | None = None
    teacher_name: str | None = Field(default=None, max_length=120)
    teacher_note: str | None = Field(default=None, max_length=5000)


class StudentActivityOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    user_name: str | None = None
    course_id: int
    course_name: str | None = None
    topic: str
    activity_date: UtcDateTime
    attendance_status: str = "PRESENT"
    attendance_confirmed_at: UtcDateTime | None = None
    length_of_study: str = "60 min"
    activity_description: str | None = None
    material_url: str | None = None
    project_url: str | None = None
    learning_focus: list[str] | None = None
    common_assessment: dict | None = None
    dynamic_assessment: dict | None = None
    optional_assessment: dict | None = None
    teacher_name: str = ""
    teacher_note: str | None = None
    created_at: UtcDateTime
    updated_at: UtcDateTime


class StudentActivityListResponse(BaseModel):
    items: list[StudentActivityOut]
    total: int
    skip: int
    limit: int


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