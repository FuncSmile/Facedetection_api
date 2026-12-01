"""Liveness/readiness and service information."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request
from sqlalchemy import func, select, text

from app.api.deps import DbSession
from app.config import settings
from app.models import Camera, Organization
from app.schemas import HealthResponse
from app.security import AuthContext, optional_api_key
from app.services.face_engine import get_face_engine
from app.utils import utcnow

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health")
def health_check(
    request: Request,
    db: DbSession,
    auth: AuthContext | None = Depends(optional_api_key),
) -> HealthResponse:
    database = "ok"
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        database = f"error: {exc}"
        logger.warning("Health check database failure: %s", exc)

    engine = getattr(request.app.state, "face_engine", None) or get_face_engine()
    manager = getattr(request.app.state, "stream_manager", None)
    counts = manager.counts() if manager is not None else {"total": 0, "online": 0, "reconnecting": 0}
    cache = engine.store.stats()

    if auth is not None and auth.is_admin:
        embeddings_cached = int(cache.get("embeddings") or 0)
        users_cached = int(cache.get("users") or 0)
        cameras_total = db.scalar(select(func.count(Camera.id))) or 0
        cameras_online = int(counts.get("online", 0))
        cameras_reconnecting = int(counts.get("reconnecting", 0))
        organizations_total = db.scalar(select(func.count(Organization.id))) or 0
    elif auth is not None:
        embeddings_cached = 0
        users_cached = 0
        cameras_total = (
            db.scalar(
                select(func.count(Camera.id)).where(
                    Camera.organization_id == auth.organization_id
                )
            )
            or 0
        )
        cameras_online = 0
        cameras_reconnecting = 0
        organizations_total = 1
    else:
        embeddings_cached = 0
        users_cached = 0
        cameras_total = 0
        cameras_online = 0
        cameras_reconnecting = 0
        organizations_total = 0
    engine_error = engine.error
    healthy = database == "ok" and engine_error is None

    return HealthResponse(
        status="ok" if healthy else "degraded",
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        database=database,
        face_engine=engine.status,
        face_engine_error=engine_error,
        embeddings_cached=embeddings_cached,
        users_cached=users_cached,
        similarity_threshold=settings.similarity_threshold,
        api_key_enabled=bool(settings.api_key.strip()),
        cameras_total=int(cameras_total),
        cameras_online=cameras_online,
        cameras_reconnecting=cameras_reconnecting,
        organizations_total=int(organizations_total),
        time=utcnow(),
    )
