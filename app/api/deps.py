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

AuthDep = Annotated[AuthContext, Depends(require_api_key)]
AuthFlexibleDep = Annotated[AuthContext, Depends(require_api_key_flexible)]