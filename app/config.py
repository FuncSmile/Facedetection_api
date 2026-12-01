"""Application configuration.

All runtime knobs are environment driven so the same code can run in
development (laptop webcam, phone IP camera) and production (managed RTSP
cameras) without modifications.  The database is PostgreSQL; the connection
string is assembled from ``DATABASE_URL`` or the individual ``POSTGRES_*``
settings below.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    app_name: str = "Multi-CCTV Face Recognition API"
    app_version: str = "1.0.0"
    environment: Literal["development", "production", "test"] = "development"
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    api_prefix: str = "/api"
    docs_url: str | None = "/docs"
    openapi_url: str | None = "/openapi.json"

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    data_dir: str = str(BASE_DIR / "data")
    uploads_dir: str = str(BASE_DIR / "uploads")
    models_dir: str = str(BASE_DIR / "models_weights")
    yunet_model_filename: str = "face_detection_yunet_2023mar.onnx"
    yunet_model_url: str = (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    )

    # ------------------------------------------------------------------
    # Database (PostgreSQL)
    # ------------------------------------------------------------------
    # Full SQLAlchemy URL.  When empty it is assembled from the POSTGRES_*
    # settings below, e.g.
    # postgresql+psycopg://face_app:secret@localhost:5432/face_recognition
    database_url: str = ""
    database_echo: bool = False
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "face_app"
    postgres_password: str = ""
    postgres_db: str = "face_recognition"

    # ------------------------------------------------------------------
    # Security
    # ------------------------------------------------------------------
    api_key: str = ""  # empty -> auth disabled (development only)
    api_key_header: str = "X-API-Key"
    secret_key: str = "change-me-before-production"
    fernet_key: str = ""  # optional explicit Fernet key
    cors_origins: str = "*"
    cors_allow_credentials: bool = False
    trusted_hosts: str = "*"
    max_upload_mb: int = 15
    max_request_mb: int = 65
    rate_limit_enabled: bool = True

    # ------------------------------------------------------------------
    # Face engine
    # ------------------------------------------------------------------
    similarity_threshold: float = 0.60
    yunet_score_threshold: float = 0.60
    yunet_nms_threshold: float = 0.30
    yunet_top_k: int = 500
    inference_max_width: int = 640
    face_crop_margin: float = 0.25
    max_faces_per_frame: int = 10
    warmup_on_startup: bool = True
    model_name: str = "Facenet512"

    # ------------------------------------------------------------------
    # Stream workers
    # ------------------------------------------------------------------
    frame_skip: int = 5
    detection_cooldown_seconds: int = 30
    reconnect_delay_seconds: int = 3
    inference_workers: int = 1
    stream_jpeg_fps: int = 12
    stream_jpeg_quality: int = 80
    log_unknown_faces: bool = True
    save_snapshots: bool = True
    save_unknown_snapshots: bool = False
    snapshot_jpeg_quality: int = 90
    camera_open_timeout_ms: int = 5000

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("api_prefix")
    @classmethod
    def _normalize_api_prefix(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            return "/api"
        # Guard against Git Bash / MSYS2 converting "/api" to "C:/Program Files/Git/api".
        if len(cleaned) >= 3 and cleaned[0].isalpha() and cleaned[1] == ":" and cleaned[2] in ("/", "\\"):
            marker = "/Git/"
            idx = cleaned.replace("\\", "/").find(marker)
            if idx != -1:
                cleaned = "/" + cleaned.replace("\\", "/")[idx + len(marker) :].lstrip("/")
            else:
                return "/api"
        if not cleaned.startswith("/"):
            cleaned = f"/{cleaned}"
        cleaned = cleaned.rstrip("/")
        return cleaned

    @field_validator("similarity_threshold", "yunet_score_threshold")
    @classmethod
    def _unit_interval(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("must be between 0.0 and 1.0")
        return value

    @field_validator("frame_skip", "detection_cooldown_seconds", "reconnect_delay_seconds")
    @classmethod
    def _non_negative_int(cls, value: int) -> int:
        if value < 0:
            raise ValueError("must be >= 0")
        return value

    @field_validator("inference_workers")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value

    @field_validator("inference_max_width")
    @classmethod
    def _inference_width(cls, value: int) -> int:
        if value < 160:
            raise ValueError("must be >= 160")
        return value

    @field_validator("stream_jpeg_quality", "snapshot_jpeg_quality")
    @classmethod
    def _jpeg_quality(cls, value: int) -> int:
        if not 30 <= value <= 100:
            raise ValueError("must be between 30 and 100")
        return value

    # ------------------------------------------------------------------
    # Derived values
    # ------------------------------------------------------------------
    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir).expanduser().resolve()

    @property
    def uploads_path(self) -> Path:
        return Path(self.uploads_dir).expanduser().resolve()

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir).expanduser().resolve()

    @property
    def enrollments_path(self) -> Path:
        return self.uploads_path / "enrollments"

    @property
    def snapshots_path(self) -> Path:
        return self.uploads_path / "snapshots"

    @property
    def yunet_model_path(self) -> Path:
        return self.models_path / self.yunet_model_filename

    @property
    def resolved_database_url(self) -> str:
        if self.database_url.strip():
            return self.database_url.strip()
        user = quote(self.postgres_user, safe="")
        password = quote(self.postgres_password, safe="")
        credentials = f"{user}:{password}" if password else user
        return (
            f"postgresql+psycopg://{credentials}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_request_bytes(self) -> int:
        return self.max_request_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        raw = self.cors_origins.strip()
        if raw == "*" or not raw:
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def trusted_host_list(self) -> list[str]:
        raw = self.trusted_hosts.strip()
        if raw == "*" or not raw:
            return ["*"]
        return [host.strip() for host in raw.split(",") if host.strip()]

    def ensure_directories(self) -> None:
        for path in (
            self.data_path,
            self.uploads_path,
            self.enrollments_path,
            self.snapshots_path,
            self.models_path,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
