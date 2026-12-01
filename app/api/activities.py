"""Student Activity management (Coding Bee — attendance & learning reports)."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select

from app.api.deps import AuthDep, DbSession
from app.models import Course, StudentActivity, User
from app.schemas import (
    StudentActivityCreate,
    StudentActivityListResponse,
    StudentActivityOut,
    StudentActivityUpdate,
)
from app.security import AuthContext, require_api_key
from app.utils import utcnow

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/activities", tags=["Student Activities"])


def _activity_or_404(
    db, activity_id: int, auth: AuthContext,
) -> StudentActivity:
    activity = db.get(StudentActivity, activity_id)
    if activity is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Activity not found",
        )
    return activity


def _clean_json(value):
    """Serialize a dict/list to compact JSON, or None."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _parse_json(value: str | None):
    """Parse a JSON string to a Python object, or None."""
    if not value:
        return None
    try:
        parsed = json.loads(value)
        return parsed
    except (json.JSONDecodeError, TypeError):
        return None


def _activity_out(activity: StudentActivity) -> StudentActivityOut:
    user_name = None
    course_name = None
    if activity.user_id:
        user = activity.user
        if user is not None:
            user_name = user.name
    if activity.course_id:
        course = activity.course
        if course is not None:
            course_name = course.name

    return StudentActivityOut(
        id=activity.id,
        user_id=activity.user_id,
        user_name=user_name,
        course_id=activity.course_id,
        course_name=course_name,
        topic=activity.topic,
        activity_date=activity.activity_date,
        attendance_status=activity.attendance_status,
        attendance_confirmed_at=activity.attendance_confirmed_at,
        length_of_study=activity.length_of_study,
        activity_description=activity.activity_description,
        material_url=activity.material_url,
        project_url=activity.project_url,
        learning_focus=_parse_json(activity.learning_focus_json),
        common_assessment=_parse_json(activity.common_assessment_json),
        dynamic_assessment=_parse_json(activity.dynamic_assessment_json),
        optional_assessment=_parse_json(activity.optional_assessment_json),
        teacher_name=activity.teacher_name or "",
        teacher_note=activity.teacher_note,
        created_at=activity.created_at,
        updated_at=activity.updated_at,
    )


@router.post(
    "",
    response_model=StudentActivityOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a student activity record",
    dependencies=[Depends(require_api_key)],
)
def create_activity(
    payload: StudentActivityCreate,
    db: DbSession,
    auth: AuthDep,
) -> StudentActivityOut:
    # Verify user exists
    user = db.get(User, payload.user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    # Verify course exists
    course = db.get(Course, payload.course_id)
    if course is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Course not found.",
        )

    activity_date = payload.activity_date or utcnow()

    activity = StudentActivity(
        user_id=payload.user_id,
        course_id=payload.course_id,
        topic=payload.topic.strip(),
        activity_date=activity_date,
        attendance_status=payload.attendance_status,
        attendance_confirmed_at=(
            utcnow()
            if payload.attendance_status in ("PRESENT", "LATE")
            else None
        ),
        length_of_study=payload.length_of_study,
        activity_description=(
            (payload.activity_description or "").strip() or None
        ),
        material_url=(payload.material_url or "").strip() or None,
        project_url=(payload.project_url or "").strip() or None,
        learning_focus_json=_clean_json(payload.learning_focus),
        common_assessment_json=_clean_json(payload.common_assessment),
        dynamic_assessment_json=_clean_json(payload.dynamic_assessment),
        optional_assessment_json=_clean_json(payload.optional_assessment),
        teacher_name=(payload.teacher_name or "").strip(),
        teacher_note=(payload.teacher_note or "").strip() or None,
    )

    try:
        db.add(activity)
        db.commit()
        db.refresh(activity)
    except Exception:
        db.rollback()
        logger.exception("Failed to create student activity")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not create the activity record.",
        ) from None

    logger.info(
        "Student activity %s created for user %s, course %s",
        activity.id,
        payload.user_id,
        payload.course_id,
    )
    return _activity_out(activity)


@router.get(
    "",
    response_model=StudentActivityListResponse,
    summary="List student activities",
    dependencies=[Depends(require_api_key)],
)
def list_activities(
    db: DbSession,
    auth: AuthDep,
    user_id: Annotated[int | None, Query(ge=1)] = None,
    course_id: Annotated[int | None, Query(ge=1)] = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> StudentActivityListResponse:
    filters = []
    if user_id is not None:
        filters.append(StudentActivity.user_id == user_id)
    if course_id is not None:
        filters.append(StudentActivity.course_id == course_id)

    total = (
        db.scalar(select(func.count(StudentActivity.id)).where(*filters))
        or 0
    )
    rows = (
        db.execute(
            select(StudentActivity)
            .where(*filters)
            .order_by(StudentActivity.created_at.desc(), StudentActivity.id.desc())
            .offset(skip)
            .limit(limit)
        )
        .scalars()
        .all()
    )

    return StudentActivityListResponse(
        items=[_activity_out(a) for a in rows],
        total=int(total),
        skip=skip,
        limit=limit,
    )


@router.get(
    "/{activity_id}",
    response_model=StudentActivityOut,
    summary="Get a student activity record",
    dependencies=[Depends(require_api_key)],
)
def get_activity(
    activity_id: int,
    db: DbSession,
    auth: AuthDep,
) -> StudentActivityOut:
    activity = _activity_or_404(db, activity_id, auth)
    return _activity_out(activity)


@router.patch(
    "/{activity_id}",
    response_model=StudentActivityOut,
    summary="Update a student activity record",
    dependencies=[Depends(require_api_key)],
)
def update_activity(
    activity_id: int,
    payload: StudentActivityUpdate,
    db: DbSession,
    auth: AuthDep,
) -> StudentActivityOut:
    activity = _activity_or_404(db, activity_id, auth)
    fields = payload.model_fields_set
    if not fields:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one field to update.",
        )

    if "topic" in fields and payload.topic is not None:
        activity.topic = payload.topic.strip()
    if "activity_date" in fields:
        activity.activity_date = payload.activity_date or utcnow()
    if "attendance_status" in fields and payload.attendance_status is not None:
        activity.attendance_status = payload.attendance_status
        if payload.attendance_status in ("PRESENT", "LATE"):
            activity.attendance_confirmed_at = utcnow()
    if "length_of_study" in fields and payload.length_of_study is not None:
        activity.length_of_study = payload.length_of_study
    if "activity_description" in fields:
        activity.activity_description = (
            (payload.activity_description or "").strip() or None
        )
    if "material_url" in fields:
        activity.material_url = (payload.material_url or "").strip() or None
    if "project_url" in fields:
        activity.project_url = (payload.project_url or "").strip() or None
    if "learning_focus" in fields:
        activity.learning_focus_json = _clean_json(payload.learning_focus)
    if "common_assessment" in fields:
        activity.common_assessment_json = _clean_json(payload.common_assessment)
    if "dynamic_assessment" in fields:
        activity.dynamic_assessment_json = _clean_json(
            payload.dynamic_assessment
        )
    if "optional_assessment" in fields:
        activity.optional_assessment_json = _clean_json(
            payload.optional_assessment
        )
    if "teacher_name" in fields and payload.teacher_name is not None:
        activity.teacher_name = payload.teacher_name.strip()
    if "teacher_note" in fields:
        activity.teacher_note = (payload.teacher_note or "").strip() or None

    try:
        db.commit()
        db.refresh(activity)
    except Exception:
        db.rollback()
        logger.exception("Failed to update activity %s", activity_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not update the activity.",
        ) from None

    return _activity_out(activity)


@router.delete(
    "/{activity_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a student activity record",
    dependencies=[Depends(require_api_key)],
)
def delete_activity(
    activity_id: int,
    db: DbSession,
    auth: AuthDep,
):
    activity = _activity_or_404(db, activity_id, auth)
    try:
        db.delete(activity)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to delete activity %s", activity_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not delete the activity.",
        ) from None

    logger.info("Student activity %s deleted", activity_id)