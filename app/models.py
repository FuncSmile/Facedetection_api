"""Database models for Coding Bee.

Timestamps are stored as naive UTC values (see ``app.utils.utcnow``) so the
same schema behaves identically on SQLite and PostgreSQL.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.utils import utcnow


# Valid values for User.status_tag
USER_STATUS_TAGS = ("REGISTERED", "ACTIVE", "VIP", "BLACKLIST", "VISITOR")

# Valid values for DetectionLog.event_type
EVENT_TYPES = ("VERIFIED", "UNKNOWN_ALERT", "BLACKLIST_ALERT")

# Valid values for Attendance / Activity attendance_status
ATTENDANCE_STATUSES = ("PRESENT", "LATE", "ABSENT", "EXCUSED")

# Valid values for StudentActivity length_of_study
STUDY_DURATIONS = ("< 30 min", "30 min", "45 min", "60 min", "90 min", "> 90 min")


# ------------------------------------------------------------------
# User (subject)
# ------------------------------------------------------------------
class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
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


# ------------------------------------------------------------------
# Course (Coding Bee — mata pelajaran)
# ------------------------------------------------------------------
class Course(Base):
    __tablename__ = "courses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    code: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    learning_focuses: Mapped[list["LearningFocus"]] = relationship(
        back_populates="course",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    student_activities: Mapped[list["StudentActivity"]] = relationship(
        back_populates="course",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


# ------------------------------------------------------------------
# LearningFocus (Coding Bee — fokus pembelajaran & indikator penilaian)
# ------------------------------------------------------------------
class LearningFocus(Base):
    __tablename__ = "learning_focuses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    course_id: Mapped[int] = mapped_column(
        ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True,
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    # JSON array of indicator strings
    indicators: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_default: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    course: Mapped[Course] = relationship(back_populates="learning_focuses")


# ------------------------------------------------------------------
# StudentActivity (Coding Bee — laporan aktivitas pembelajaran siswa)
# ------------------------------------------------------------------
class StudentActivity(Base):
    __tablename__ = "student_activities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True,
    )
    course_id: Mapped[int] = mapped_column(
        ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True,
    )
    # Attendance tracking at activity level
    attendance_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="PRESENT",
    )
    attendance_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    # Activity fields
    topic: Mapped[str] = mapped_column(String(300), nullable=False)
    activity_date: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)
    length_of_study: Mapped[str] = mapped_column(String(20), nullable=False, default="60 min")
    activity_description: Mapped[str | None] = mapped_column(Text, nullable=True)
    material_url: Mapped[str | None] = mapped_column(String(2000), nullable=True)
    project_url: Mapped[str | None] = mapped_column(String(2000), nullable=True)

    # Learning Focus (JSON — array of selected focus names)
    learning_focus_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Assessments (each stored as JSON)
    common_assessment_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    dynamic_assessment_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    optional_assessment_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Teacher info
    teacher_name: Mapped[str] = mapped_column(String(120), nullable=False, default="")
    teacher_note: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow, onupdate=utcnow,
    )

    user: Mapped[User] = relationship()
    course: Mapped[Course] = relationship(back_populates="student_activities")