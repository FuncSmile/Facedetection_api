"""User profiles and multi-pose face enrollment."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy import delete, func, or_, select, update

from app.api.deps import (
    AuthDep,
    AuthFlexibleDep,
    DbSession,
    EngineDep,
    ManagerDep,
    resolve_org_scope,
)
from app.config import settings
from app.models import (
    USER_STATUS_TAGS,
    DetectionLog,
    FaceEmbedding,
    Organization,
    User,
)
from app.schemas import (
    EmbeddingOut,
    UserDetailOut,
    UserListResponse,
    UserOut,
    UserUpdate,
)
from app.security import AuthContext, rate_limit, require_api_key, require_api_key_flexible
from app.services import storage
from app.services.face_engine import FaceEngine
from app.utils import utcnow

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/users", tags=["Users"])

MAX_ENROLLMENT_FILES = 6
# Guard against decompression bombs while still allowing high-resolution phones.
MAX_IMAGE_PIXELS = 40_000_000

# Valid status_tag values accepted during enrollment / update.
_VALID_STATUS_TAGS = set(USER_STATUS_TAGS)


class EnrollmentError(Exception):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass(slots=True)
class PreparedPose:
    pose_label: str
    embedding: np.ndarray
    jpeg_bytes: bytes


def _resolve_pose_labels(raw: str | None, count: int) -> list[str]:
    labels = [item.strip() for item in (raw or "").split(",") if item.strip()]
    defaults = ["front", "left", "right", "up", "down", "extra"]
    index = 0
    while len(labels) < count:
        labels.append(defaults[index] if index < len(defaults) else f"pose_{index + 1}")
        index += 1
    return [label[:40] for label in labels[:count]]


def _prepare_poses(
    engine: FaceEngine,
    raw_files: list[bytes],
    pose_labels: list[str],
) -> list[PreparedPose]:
    prepared: list[PreparedPose] = []
    errors: list[str] = []

    for index, data in enumerate(raw_files):
        label = pose_labels[index]
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            errors.append(f"Foto {index + 1}: file is not a valid JPEG/PNG/WebP image.")
            continue

        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            errors.append(f"Foto {index + 1}: image has invalid dimensions.")
            continue
        if width * height > MAX_IMAGE_PIXELS:
            errors.append(
                f"Foto {index + 1}: image is too large "
                f"({width}x{height}). Resize it to at most 40 megapixels."
            )
            continue

        detections = engine.detect(image)
        if not detections:
            errors.append(
                f"Foto {index + 1} ({label}): no face detected. Use a clear, well-lit photo."
            )
            continue

        # For enrollment, the subject is normally the largest face in the frame.
        detection = max(detections, key=lambda item: item.width * item.height)
        face = engine.crop_face(image, detection)
        if face is None:
            errors.append(f"Foto {index + 1} ({label}): face crop failed.")
            continue

        try:
            embedding = engine.extract_embedding(face)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Enrollment embedding failed for photo %s: %s", index + 1, exc)
            errors.append(f"Foto {index + 1} ({label}): embedding extraction failed.")
            continue

        stored_image = image
        height, width = stored_image.shape[:2]
        if width > 1280:
            scale = 1280 / float(width)
            stored_image = cv2.resize(
                stored_image,
                (1280, max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buffer = cv2.imencode(
            ".jpg", stored_image, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        )
        if not ok:
            errors.append(f"Foto {index + 1} ({label}): could not normalize the image.")
            continue

        prepared.append(
            PreparedPose(
                pose_label=label,
                embedding=embedding,
                jpeg_bytes=buffer.tobytes(),
            )
        )

    if errors:
        raise EnrollmentError(errors)
    return prepared


def _embedding_json(embedding: np.ndarray) -> str:
    values = [round(float(value), 8) for value in embedding.reshape(-1)]
    return json.dumps(values, separators=(",", ":"))


def _normalize_metadata_json(raw: str | None) -> str | None:
    """Validate optional subject metadata and store canonical compact JSON."""
    if raw is None:
        return None
    candidate = raw.strip()
    if not candidate:
        return None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="metadata_json must contain valid JSON.",
        ) from None
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def _embedding_out(user_id: int, embedding: FaceEmbedding) -> EmbeddingOut:
    image_url = None
    if embedding.image_path:
        image_url = (
            f"{settings.api_prefix}/users/{user_id}/embeddings/{embedding.id}/image"
        )
    return EmbeddingOut(
        id=embedding.id,
        pose_label=embedding.pose_label,
        image_url=image_url,
        created_at=embedding.created_at,
    )


def _user_out(user: User, embedding_count: int) -> UserOut:
    return UserOut(
        id=user.id,
        organization_id=user.organization_id,
        name=user.name,
        role_or_status=user.role_or_status,
        status_tag=user.status_tag,
        additional_info=user.additional_info,
        metadata_json=user.metadata_json,
        embedding_count=embedding_count,
        created_at=user.created_at,
    )


def _user_detail(db, user: User) -> UserDetailOut:  # type: ignore[no-untyped-def]
    embeddings = db.execute(
        select(FaceEmbedding)
        .where(FaceEmbedding.user_id == user.id)
        .order_by(FaceEmbedding.id)
    ).scalars().all()

    return UserDetailOut(
        **_user_out(user, len(embeddings)).model_dump(),
        embeddings=[_embedding_out(user.id, embedding) for embedding in embeddings],
    )


def _get_user_or_404(db, user_id: int, auth: AuthContext) -> User:  # type: ignore[no-untyped-def]
    user = db.get(User, user_id)
    # Cross-tenant reads return 404 so a tenant cannot probe other tenants' ids.
    if user is None or (not auth.is_admin and user.organization_id != auth.organization_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return user


@router.post(
    "/register",
    response_model=UserDetailOut,
    status_code=status.HTTP_201_CREATED,
    summary="Register a person with 1-6 pose photos",
    dependencies=[
        Depends(require_api_key),
        Depends(rate_limit(10, 60, "users-register")),
    ],
)
async def register_user(
    name: Annotated[str, Form(min_length=1, max_length=120)],
    files: Annotated[
        list[UploadFile],
        File(description="1-6 face photos (front, left, right recommended)"),
    ],
    db: DbSession,
    manager: ManagerDep,
    engine: EngineDep,
    auth: AuthDep,
    role_or_status: Annotated[str, Form(max_length=80)] = "Umum",
    additional_info: Annotated[str | None, Form(max_length=2000)] = None,
    pose_labels: Annotated[
        str | None,
        Form(description="Optional comma-separated labels, e.g. front,left,right"),
    ] = None,
    organization_id: Annotated[int | None, Form()] = None,
    status_tag: Annotated[str | None, Form(max_length=32)] = None,
    metadata_json: Annotated[str | None, Form(max_length=5000)] = None,
) -> UserDetailOut:
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="name must not be blank.",
        )

    if not 1 <= len(files) <= MAX_ENROLLMENT_FILES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Upload between 1 and {MAX_ENROLLMENT_FILES} face photos.",
        )

    # Tenant keys cannot enroll a subject into a different organization.
    organization_id = resolve_org_scope(auth, organization_id)

    # Validate organization_id if provided.
    if organization_id is not None:
        org = db.get(Organization, organization_id)
        if org is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Organization with id {organization_id} does not exist.",
            )

    # Validate status_tag if provided.
    resolved_tag = "REGISTERED"
    if status_tag is not None:
        upper_tag = status_tag.strip().upper()
        if upper_tag not in _VALID_STATUS_TAGS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid status_tag. Choose from: {', '.join(sorted(_VALID_STATUS_TAGS))}",
            )
        resolved_tag = upper_tag

    normalized_metadata = _normalize_metadata_json(metadata_json)

    raw_files: list[bytes] = []
    for index, upload in enumerate(files, start=1):
        try:
            data = await upload.read(settings.max_upload_bytes + 1)
        finally:
            await upload.close()

        if not data:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"File {index} is empty.",
            )
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"File {index} exceeds the {settings.max_upload_mb} MB limit."
                ),
            )
        raw_files.append(data)

    labels = _resolve_pose_labels(pose_labels, len(raw_files))

    if engine.status == "error":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Face engine is unavailable: {engine.error or 'initialization failed'}",
        )

    try:
        prepared = await run_in_threadpool(_prepare_poses, engine, raw_files, labels)
    except EnrollmentError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": "Face enrollment failed", "errors": exc.errors},
        ) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Face enrollment pipeline failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Face engine failed: {exc}",
        ) from exc

    user = User(
        organization_id=organization_id,
        name=clean_name,
        role_or_status=(role_or_status or "Umum").strip() or "Umum",
        status_tag=resolved_tag,
        additional_info=(additional_info or "").strip() or None,
        metadata_json=normalized_metadata or "{}",
    )

    try:
        db.add(user)
        db.flush()

        subdir = f"enrollments/user_{user.id}"
        for index, pose in enumerate(prepared, start=1):
            path = storage.save_image_bytes(
                pose.jpeg_bytes,
                subdir,
                f"pose_{index}_{pose.pose_label}",
                extension=".jpg",
            )
            db.add(
                FaceEmbedding(
                    user_id=user.id,
                    pose_label=pose.pose_label,
                    embedding_json=_embedding_json(pose.embedding),
                    image_path=storage.relative_path(path),
                )
            )

        db.commit()
    except Exception:
        db.rollback()
        if user.id is not None:
            storage.delete_enrollment_directory(user.id)
        logger.exception("Failed to persist user enrollment")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save the user enrollment.",
        ) from None

    try:
        manager.reload_embeddings(db)
    except Exception:  # noqa: BLE001
        logger.exception("Enrollment saved but the face cache could not be reloaded")

    logger.info("User %s (%s) enrolled with %s poses", user.id, user.name, len(prepared))
    return _user_detail(db, user)


@router.get(
    "",
    response_model=UserListResponse,
    summary="List registered users",
    dependencies=[Depends(require_api_key)],
)
def list_users(
    db: DbSession,
    auth: AuthDep,
    search: Annotated[str | None, Query(max_length=120)] = None,
    organization_id: Annotated[int | None, Query(ge=1)] = None,
    status_tag: Annotated[str | None, Query(max_length=32)] = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> UserListResponse:
    filters = []
    organization_id = resolve_org_scope(auth, organization_id)
    if search:
        pattern = f"%{search.strip()}%"
        filters.append(
            or_(User.name.ilike(pattern), User.role_or_status.ilike(pattern))
        )
    if organization_id is not None:
        filters.append(User.organization_id == organization_id)
    if status_tag is not None:
        filters.append(User.status_tag == status_tag.strip().upper())

    total = db.scalar(select(func.count(User.id)).where(*filters)) or 0
    rows = db.execute(
        select(User, func.count(FaceEmbedding.id))
        .outerjoin(FaceEmbedding, FaceEmbedding.user_id == User.id)
        .where(*filters)
        .group_by(User.id)
        .order_by(User.created_at.desc(), User.id.desc())
        .offset(skip)
        .limit(limit)
    ).all()

    return UserListResponse(
        items=[_user_out(user, int(count)) for user, count in rows],
        total=int(total),
        skip=skip,
        limit=limit,
    )


@router.get(
    "/{user_id}",
    response_model=UserDetailOut,
    summary="Get a user and all enrolled poses",
    dependencies=[Depends(require_api_key)],
)
def get_user(user_id: int, db: DbSession, auth: AuthDep) -> UserDetailOut:
    user = _get_user_or_404(db, user_id, auth)
    return _user_detail(db, user)


@router.patch(
    "/{user_id}",
    response_model=UserDetailOut,
    summary="Update a user's profile",
    dependencies=[Depends(require_api_key)],
)
def update_user(
    user_id: int,
    payload: UserUpdate,
    db: DbSession,
    manager: ManagerDep,
    auth: AuthDep,
) -> UserDetailOut:
    user = _get_user_or_404(db, user_id, auth)
    fields = payload.model_fields_set
    if not fields:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one field to update.",
        )
    if "name" in fields:
        if payload.name is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="name cannot be null.",
            )
        user.name = payload.name.strip()
    if "role_or_status" in fields:
        if payload.role_or_status is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="role_or_status cannot be null.",
            )
        user.role_or_status = payload.role_or_status.strip()
    if "status_tag" in fields:
        if payload.status_tag is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="status_tag cannot be null.",
            )
        user.status_tag = payload.status_tag
    if "additional_info" in fields:
        user.additional_info = (payload.additional_info or "").strip() or None
    if "metadata_json" in fields:
        user.metadata_json = _normalize_metadata_json(payload.metadata_json)

    try:
        db.commit()
        db.refresh(user)
    except Exception:
        db.rollback()
        logger.exception("Failed to update user %s", user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not update the user.",
        ) from None

    try:
        manager.reload_embeddings(db)
    except Exception:  # noqa: BLE001
        logger.exception("User %s updated but the face cache could not be reloaded", user_id)

    logger.info("User %s updated", user.id)
    return _user_detail(db, user)


@router.get(
    "/{user_id}/embeddings/{embedding_id}/image",
    summary="Fetch an enrollment photo",
    dependencies=[Depends(require_api_key_flexible)],
    response_class=FileResponse,
)
def get_enrollment_image(
    user_id: int, embedding_id: int, db: DbSession, auth: AuthFlexibleDep
) -> FileResponse:
    embedding = db.get(FaceEmbedding, embedding_id)
    if embedding is None or embedding.user_id != user_id or not embedding.image_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")

    # Enrollment photos belong to the tenant that owns the subject.
    user = db.get(User, user_id)
    if user is None or (not auth.is_admin and user.organization_id != auth.organization_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")

    try:
        path = storage.resolve_stored_path(embedding.image_path)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found") from None

    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found")

    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.delete(
    "/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a user, their embeddings, and enrollment photos",
    dependencies=[Depends(require_api_key)],
)
def delete_user(user_id: int, db: DbSession, manager: ManagerDep, auth: AuthDep) -> Response:
    user = _get_user_or_404(db, user_id, auth)

    try:
        # Explicit cleanup keeps deletion correct on databases migrated from the
        # older schema, where the foreign-key actions may not exist yet.
        db.execute(
            update(DetectionLog)
            .where(DetectionLog.user_id == user.id)
            .values(user_id=None)
        )
        db.execute(delete(FaceEmbedding).where(FaceEmbedding.user_id == user.id))
        db.delete(user)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to delete user %s", user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not delete the user.",
        ) from None

    storage.delete_enrollment_directory(user_id)

    try:
        manager.reload_embeddings(db)
        # Keep an audit trail in the server log even though detection rows are preserved.
        logger.info("User %s deleted; detection logs kept with user_id=NULL at %s", user_id, utcnow())
    except Exception:  # noqa: BLE001
        logger.exception("User deleted but the face cache could not be reloaded")

    return Response(status_code=status.HTTP_204_NO_CONTENT)
