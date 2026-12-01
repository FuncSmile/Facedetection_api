"""Detection history, statistics, and snapshot retrieval."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import distinct, func, select

from app.api.deps import AuthDep, AuthFlexibleDep, DbSession, resolve_org_scope
from app.config import settings
from app.models import Camera, DetectionLog, User
from app.schemas import (
    CameraStat,
    DetectionLogListResponse,
    DetectionLogOut,
    DetectionStatsResponse,
    UserStat,
)
from app.security import require_api_key, require_api_key_flexible
from app.services import storage
from app.utils import utcnow

router = APIRouter(prefix="/logs", tags=["Detection Logs"])


def _naive_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


@router.get(
    "",
    response_model=DetectionLogListResponse,
    summary="List detection history",
    dependencies=[Depends(require_api_key)],
)
def list_logs(
    db: DbSession,
    auth: AuthDep,
    camera_id: Annotated[int | None, Query(ge=1)] = None,
    user_id: Annotated[int | None, Query(ge=1)] = None,
    organization_id: Annotated[int | None, Query(ge=1)] = None,
    event_type: Annotated[str | None, Query(max_length=32)] = None,
    known: Annotated[bool | None, Query(description="true = known, false = unknown")] = None,
    start_time: Annotated[datetime | None, Query()] = None,
    end_time: Annotated[datetime | None, Query()] = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> DetectionLogListResponse:
    start_value = _naive_utc(start_time)
    end_value = _naive_utc(end_time)
    if start_value and end_value and start_value > end_value:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="start_time must be before end_time",
        )

    filters = []
    if camera_id is not None:
        filters.append(DetectionLog.camera_id == camera_id)
    if user_id is not None:
        filters.append(DetectionLog.user_id == user_id)
    organization_id = resolve_org_scope(auth, organization_id)
    if organization_id is not None:
        filters.append(DetectionLog.organization_id == organization_id)
    if event_type is not None:
        filters.append(DetectionLog.event_type == event_type.strip().upper())
    if known is not None:
        filters.append(DetectionLog.is_known.is_(known))
    if start_value is not None:
        filters.append(DetectionLog.detected_at >= start_value)
    if end_value is not None:
        filters.append(DetectionLog.detected_at <= end_value)

    total = db.scalar(select(func.count(DetectionLog.id)).where(*filters)) or 0
    rows = db.execute(
        select(DetectionLog, User.name, Camera.location_name)
        .outerjoin(User, User.id == DetectionLog.user_id)
        .join(Camera, Camera.id == DetectionLog.camera_id)
        .where(*filters)
        .order_by(DetectionLog.detected_at.desc(), DetectionLog.id.desc())
        .offset(skip)
        .limit(limit)
    ).all()

    items = [
        DetectionLogOut(
            id=log.id,
            organization_id=log.organization_id,
            user_id=log.user_id,
            user_name=user_name,
            camera_id=log.camera_id,
            camera_location=camera_location,
            event_type=log.event_type,
            confidence_score=log.confidence_score,
            is_known=log.is_known,
            snapshot_url=(
                f"{settings.api_prefix}/logs/{log.id}/snapshot"
                if log.snapshot_path
                else None
            ),
            detected_at=log.detected_at,
        )
        for log, user_name, camera_location in rows
    ]

    return DetectionLogListResponse(
        items=items,
        total=int(total),
        skip=skip,
        limit=limit,
    )


@router.get(
    "/stats",
    response_model=DetectionStatsResponse,
    summary="Detection statistics for a time window",
    dependencies=[Depends(require_api_key)],
)
def detection_stats(
    db: DbSession,
    auth: AuthDep,
    period_hours: Annotated[int, Query(ge=1, le=720)] = 24,
    organization_id: Annotated[int | None, Query(ge=1)] = None,
) -> DetectionStatsResponse:
    since = utcnow() - timedelta(hours=period_hours)
    base_filters = [DetectionLog.detected_at >= since]
    organization_id = resolve_org_scope(auth, organization_id)
    if organization_id is not None:
        base_filters.append(DetectionLog.organization_id == organization_id)

    total = db.scalar(
        select(func.count(DetectionLog.id)).where(*base_filters)
    ) or 0
    known = db.scalar(
        select(func.count(DetectionLog.id)).where(*base_filters, DetectionLog.is_known.is_(True))
    ) or 0
    unique_users = db.scalar(
        select(func.count(distinct(DetectionLog.user_id))).where(
            *base_filters, DetectionLog.user_id.is_not(None)
        )
    ) or 0

    camera_rows = db.execute(
        select(
            DetectionLog.camera_id,
            Camera.location_name,
            func.count(DetectionLog.id),
            func.count(distinct(DetectionLog.user_id)),
        )
        .join(Camera, Camera.id == DetectionLog.camera_id)
        .where(*base_filters)
        .group_by(DetectionLog.camera_id, Camera.location_name)
        .order_by(func.count(DetectionLog.id).desc())
    ).all()

    user_rows = db.execute(
        select(User.id, User.name, func.count(DetectionLog.id))
        .join(DetectionLog, DetectionLog.user_id == User.id)
        .where(*base_filters)
        .group_by(User.id, User.name)
        .order_by(func.count(DetectionLog.id).desc())
        .limit(10)
    ).all()

    return DetectionStatsResponse(
        period_hours=period_hours,
        since=since,
        total_detections=int(total),
        known_detections=int(known),
        unknown_detections=int(total - known),
        unique_users=int(unique_users),
        detections_by_camera=[
            CameraStat(
                camera_id=camera_id,
                location_name=location_name,
                detections=int(count),
                unique_users=int(unique),
            )
            for camera_id, location_name, count, unique in camera_rows
        ],
        top_users=[
            UserStat(user_id=user_id, name=name, detections=int(count))
            for user_id, name, count in user_rows
        ],
    )


@router.get(
    "/{log_id}/snapshot",
    summary="Fetch the face snapshot for a detection",
    dependencies=[Depends(require_api_key_flexible)],
    response_class=FileResponse,
)
def get_log_snapshot(
    log_id: int, db: DbSession, auth: AuthFlexibleDep
) -> FileResponse:
    log = db.get(DetectionLog, log_id)
    if (
        log is None
        or not log.snapshot_path
        or (not auth.is_admin and log.organization_id != auth.organization_id)
    ):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Snapshot not found")

    try:
        path = storage.resolve_stored_path(log.snapshot_path)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Snapshot not found") from None

    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Snapshot not found")

    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "private, max-age=300",
            "Content-Disposition": "inline",
        },
    )
