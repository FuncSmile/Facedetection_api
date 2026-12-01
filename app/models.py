"""Database models.

Timestamps are stored as naive UTC values (see ``app.utils.utcnow``) so the
same schema behaves identically on SQLite and PostgreSQL.

Multi-tenant additions
----------------------
* ``Organization`` represents an institution (school, café, office) that owns
  users, cameras, and detection logs.
* ``User.organization_id``, ``Camera.organization_id``, and
  ``DetectionLog.organization_id`` are **nullable** so that existing
  single-tenant data continues to work without migration scripts.
* ``User.status_tag`` enables per-subject classification (ACTIVE, VIP,
  BLACKLIST, VISITOR, …).
* ``Camera.alert_on_unknown`` controls whether unknown-face events trigger a
  webhook alert for security-oriented deployments.
* ``DetectionLog.event_type`` captures the semantic meaning of each detection
  (VERIFIED, UNKNOWN_ALERT, BLACKLIST_ALERT).
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.utils import utcnow


# ------------------------------------------------------------------
# Organization (multi-tenant root)
# ------------------------------------------------------------------
class Organization(Base):
    __tablename__ = "organizations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    category: Mapped[str] = mapped_column(
        String(32), nullable=False, default="GENERAL",
    )
    webhook_url: Mapped[str | None] = mapped_column(String(2000), nullable=True)
    # SHA-256 digest of the tenant's API key. The plaintext key is never stored.
    api_key_hash: Mapped[str | None] = mapped_column(
        String(64), nullable=True, unique=True, index=True,
    )
    # Last four characters, shown in the UI so administrators can identify a key.
    api_key_hint: Mapped[str | None] = mapped_column(String(8), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    users: Mapped[list["User"]] = relationship(
        back_populates="organization",
        # "delete" (not "delete-orphan"): organization_id is nullable, and
        # detaching a subject from a tenant must not delete the subject.
        cascade="all, delete",
        passive_deletes=True,
    )
    cameras: Mapped[list["Camera"]] = relationship(
        back_populates="organization",
        cascade="all, delete",
        passive_deletes=True,
    )


# Valid values for Organization.category
ORGANIZATION_CATEGORIES = ("EDUCATION", "BUSINESS", "SECURITY", "GENERAL")

# Valid values for User.status_tag
USER_STATUS_TAGS = ("REGISTERED", "ACTIVE", "VIP", "BLACKLIST", "VISITOR")

# Valid values for DetectionLog.event_type
EVENT_TYPES = ("VERIFIED", "UNKNOWN_ALERT", "BLACKLIST_ALERT")


# ------------------------------------------------------------------
# User (subject)
# ------------------------------------------------------------------
class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[int | None] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), nullable=True, index=True,
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    role_or_status: Mapped[str] = mapped_column(String(80), nullable=False, default="Umum")
    status_tag: Mapped[str] = mapped_column(
        String(32), nullable=False, default="REGISTERED", index=True,
    )
    additional_info: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[str | None] = mapped_column(
        Text, nullable=True, default="{}",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    organization: Mapped[Organization | None] = relationship(back_populates="users")
    embeddings: Mapped[list["FaceEmbedding"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


# ------------------------------------------------------------------
# FaceEmbedding
# ------------------------------------------------------------------
class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True,
    )
    pose_label: Mapped[str] = mapped_column(String(40), nullable=False, default="front")
    embedding_json: Mapped[str] = mapped_column(Text, nullable=False)
    image_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    user: Mapped[User] = relationship(back_populates="embeddings")


# ------------------------------------------------------------------
# Camera
# ------------------------------------------------------------------
class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[int | None] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), nullable=True, index=True,
    )
    location_name: Mapped[str] = mapped_column(String(120), nullable=False)
    brand: Mapped[str] = mapped_column(String(32), nullable=False, default="CUSTOM")
    source_type: Mapped[str] = mapped_column(String(16), nullable=False, default="rtsp")
    ip_address: Mapped[str | None] = mapped_column(String(255), nullable=True)
    port: Mapped[int | None] = mapped_column(Integer, nullable=True)
    username: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # Fernet-encrypted RTSP/HTTP password. Never returned by the API.
    password_encrypted: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Credential-free URL. Credentials are injected at runtime.
    rtsp_url: Mapped[str] = mapped_column(String(1000), nullable=False)
    device_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    alert_on_unknown: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    organization: Mapped[Organization | None] = relationship(back_populates="cameras")
    logs: Mapped[list["DetectionLog"]] = relationship(
        back_populates="camera",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


# ------------------------------------------------------------------
# DetectionLog
# ------------------------------------------------------------------
class DetectionLog(Base):
    __tablename__ = "detection_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    organization_id: Mapped[int | None] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"), nullable=True, index=True,
    )
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True,
    )
    camera_id: Mapped[int] = mapped_column(
        ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True,
    )
    event_type: Mapped[str] = mapped_column(
        String(32), nullable=False, default="VERIFIED", index=True,
    )
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    is_known: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    snapshot_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow, index=True,
    )

    user: Mapped[User | None] = relationship()
    camera: Mapped[Camera] = relationship(back_populates="logs")
