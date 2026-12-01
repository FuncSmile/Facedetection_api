"""Course and Learning Focus management (Coding Bee curriculum)."""

from __future__ import annotations

import json
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select

from app.api.deps import AuthDep, DbSession
from app.models import Course, LearningFocus
from app.schemas import (
    CourseCreate,
    CourseListResponse,
    CourseOut,
    CourseUpdate,
    LearningFocusCreate,
    LearningFocusListResponse,
    LearningFocusOut,
    LearningFocusUpdate,
)
from app.security import AuthContext, require_api_key

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/courses", tags=["Courses"])


def _course_or_404(
    db, course_id: int, auth: AuthContext,
) -> Course:
    course = db.get(Course, course_id)
    if course is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Course not found",
        )
    return course


# ---------------------------------------------------------------------------
# Courses
# ---------------------------------------------------------------------------


@router.post(
    "",
    response_model=CourseOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create a course",
    dependencies=[Depends(require_api_key)],
)
def create_course(
    payload: CourseCreate,
    db: DbSession,
    auth: AuthDep,
) -> CourseOut:
    existing = db.scalar(
        select(Course).where(Course.code == payload.code.strip().upper())
    )
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Course with code '{payload.code.strip()}' already exists.",
        )

    course = Course(
        name=payload.name.strip(),
        code=payload.code.strip().upper(),
        description=(payload.description or "").strip() or None,
    )
    try:
        db.add(course)
        db.commit()
        db.refresh(course)
    except Exception:
        db.rollback()
        logger.exception("Failed to create course")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not create the course.",
        ) from None

    logger.info("Course %s (%s) created", course.id, course.code)
    return CourseOut(
        id=course.id,
        name=course.name,
        code=course.code,
        description=course.description,
        created_at=course.created_at,
    )


@router.get(
    "",
    response_model=CourseListResponse,
    summary="List courses",
    dependencies=[Depends(require_api_key)],
)
def list_courses(
    db: DbSession,
    auth: AuthDep,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> CourseListResponse:
    total = db.scalar(select(func.count(Course.id))) or 0
    rows = db.execute(
        select(Course)
        .order_by(Course.created_at.desc(), Course.id.desc())
        .offset(skip)
        .limit(limit)
    ).scalars().all()

    return CourseListResponse(
        items=[
            CourseOut(
                id=c.id,
                name=c.name,
                code=c.code,
                description=c.description,
                created_at=c.created_at,
            )
            for c in rows
        ],
        total=int(total),
    )


@router.get(
    "/{course_id}",
    response_model=CourseOut,
    summary="Get a course",
    dependencies=[Depends(require_api_key)],
)
def get_course(
    course_id: int, db: DbSession, auth: AuthDep,
) -> CourseOut:
    course = _course_or_404(db, course_id, auth)
    return CourseOut(
        id=course.id,
        name=course.name,
        code=course.code,
        description=course.description,
        created_at=course.created_at,
    )


@router.patch(
    "/{course_id}",
    response_model=CourseOut,
    summary="Update a course",
    dependencies=[Depends(require_api_key)],
)
def update_course(
    course_id: int,
    payload: CourseUpdate,
    db: DbSession,
    auth: AuthDep,
) -> CourseOut:
    course = _course_or_404(db, course_id, auth)
    fields = payload.model_fields_set
    if not fields:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one field to update.",
        )

    if "name" in fields and payload.name is not None:
        course.name = payload.name.strip()
    if "code" in fields and payload.code is not None:
        course.code = payload.code.strip().upper()
    if "description" in fields:
        course.description = (payload.description or "").strip() or None

    try:
        db.commit()
        db.refresh(course)
    except Exception:
        db.rollback()
        logger.exception("Failed to update course %s", course_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not update the course.",
        ) from None

    logger.info("Course %s updated", course.id)
    return CourseOut(
        id=course.id,
        name=course.name,
        code=course.code,
        description=course.description,
        created_at=course.created_at,
    )


@router.delete(
    "/{course_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a course",
    dependencies=[Depends(require_api_key)],
)
def delete_course(
    course_id: int, db: DbSession, auth: AuthDep,
):
    course = _course_or_404(db, course_id, auth)
    try:
        db.delete(course)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to delete course %s", course_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not delete the course.",
        ) from None

    logger.info("Course %s deleted", course_id)


# ---------------------------------------------------------------------------
# Learning Focuses
# ---------------------------------------------------------------------------


def _focus_or_404(
    db, focus_id: int, auth: AuthContext,
) -> LearningFocus:
    focus = db.get(LearningFocus, focus_id)
    if focus is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Learning focus not found",
        )
    return focus


def _indicators_to_json(indicators: list[str] | None) -> str | None:
    if not indicators:
        return None
    return json.dumps(indicators, ensure_ascii=False)


def _indicators_from_json(value: str | None) -> list[str] | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        return None
    except (json.JSONDecodeError, TypeError):
        return None


def _focus_out(focus: LearningFocus, course_name: str | None = None) -> LearningFocusOut:
    return LearningFocusOut(
        id=focus.id,
        course_id=focus.course_id,
        course_name=course_name or f"Course {focus.course_id}",
        name=focus.name,
        indicators=_indicators_from_json(focus.indicators),
        is_default=focus.is_default,
        created_at=focus.created_at,
    )


@router.post(
    "/{course_id}/focuses",
    response_model=LearningFocusOut,
    status_code=status.HTTP_201_CREATED,
    summary="Add a learning focus to a course",
    dependencies=[Depends(require_api_key)],
)
def create_learning_focus(
    course_id: int,
    payload: LearningFocusCreate,
    db: DbSession,
    auth: AuthDep,
) -> LearningFocusOut:
    course = _course_or_404(db, course_id, auth)

    focus = LearningFocus(
        course_id=course.id,
        name=payload.name.strip(),
        indicators=_indicators_to_json(payload.indicators),
        is_default=payload.is_default,
    )
    try:
        db.add(focus)
        db.commit()
        db.refresh(focus)
    except Exception:
        db.rollback()
        logger.exception("Failed to create learning focus")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not create the learning focus.",
        ) from None

    logger.info(
        "Learning focus %s created for course %s", focus.id, course_id,
    )
    return _focus_out(focus, course.name)


@router.get(
    "/{course_id}/focuses",
    response_model=LearningFocusListResponse,
    summary="List learning focuses for a course",
    dependencies=[Depends(require_api_key)],
)
def list_learning_focuses(
    course_id: int,
    db: DbSession,
    auth: AuthDep,
    default_only: Annotated[bool, Query()] = False,
) -> LearningFocusListResponse:
    course = _course_or_404(db, course_id, auth)
    filters = [LearningFocus.course_id == course.id]
    if default_only:
        filters.append(LearningFocus.is_default.is_(True))

    rows = db.execute(
        select(LearningFocus)
        .where(*filters)
        .order_by(LearningFocus.is_default.desc(), LearningFocus.id)
    ).scalars().all()

    return LearningFocusListResponse(
        items=[_focus_out(f, course.name) for f in rows],
        total=len(rows),
    )


@router.patch(
    "/focuses/{focus_id}",
    response_model=LearningFocusOut,
    summary="Update a learning focus",
    dependencies=[Depends(require_api_key)],
)
def update_learning_focus(
    focus_id: int,
    payload: LearningFocusUpdate,
    db: DbSession,
    auth: AuthDep,
) -> LearningFocusOut:
    focus = _focus_or_404(db, focus_id, auth)
    fields = payload.model_fields_set
    if not fields:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one field to update.",
        )

    if "name" in fields and payload.name is not None:
        focus.name = payload.name.strip()
    if "indicators" in fields:
        focus.indicators = _indicators_to_json(payload.indicators)
    if "is_default" in fields and payload.is_default is not None:
        focus.is_default = payload.is_default

    try:
        db.commit()
        db.refresh(focus)
    except Exception:
        db.rollback()
        logger.exception("Failed to update learning focus %s", focus_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not update the learning focus.",
        ) from None

    course = db.get(Course, focus.course_id)
    return _focus_out(focus, course.name if course else None)


@router.delete(
    "/focuses/{focus_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a learning focus",
    dependencies=[Depends(require_api_key)],
)
def delete_learning_focus(
    focus_id: int, db: DbSession, auth: AuthDep,
):
    focus = _focus_or_404(db, focus_id, auth)
    try:
        db.delete(focus)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to delete learning focus %s", focus_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not delete the learning focus.",
        ) from None

    logger.info("Learning focus %s deleted", focus_id)