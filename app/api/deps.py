"""FastAPI dependencies shared by routers."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.security import AuthContext, require_api_key, require_api_key_flexible
from app.services.face_engine import FaceEngine, get_face_engine
from app.workers.stream_manager import StreamManager

DbSession = Annotated[Session, Depends(get_db)]


def get_stream_manager(request: Request) -> StreamManager:
    manager = getattr(request.app.state, "stream_manager", None)
    if manager is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Stream manager is not initialized",
        )
    return manager


def get_engine(request: Request) -> FaceEngine:
    engine = getattr(request.app.state, "face_engine", None)
    return engine or get_face_engine()


ManagerDep = Annotated[StreamManager, Depends(get_stream_manager)]
EngineDep = Annotated[FaceEngine, Depends(get_engine)]

# Resolved authentication context.  Admin keys (``API_KEY``) see every tenant;
# organization keys are pinned to a single ``organization_id``.
AuthDep = Annotated[AuthContext, Depends(require_api_key)]
AuthFlexibleDep = Annotated[AuthContext, Depends(require_api_key_flexible)]


def resolve_org_scope(
    auth: AuthContext, requested: int | None = None
) -> int | None:
    """Return the organization filter a request is allowed to use.

    Administrators may query any organization (or all of them).  A tenant key
    can only ever access its own organization, even if the client supplies a
    different ``organization_id``.
    """
    if auth.is_admin:
        return requested
    if requested is not None and requested != auth.organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this organization.",
        )
    return auth.organization_id


def require_admin(auth: AuthContext) -> None:
    """Reject tenant keys on administrator-only operations."""
    if not auth.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator API key required.",
        )


def ensure_org_access(auth: AuthContext, organization_id: int | None) -> None:
    """Hide resources that belong to another tenant (404, not 403)."""
    if auth.is_admin:
        return
    if organization_id != auth.organization_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found"
        )
