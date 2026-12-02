"""OpenAI-compatible /v1/models endpoint.

Some AI agents / tools probe ``GET /v1/models`` during discovery.
This router satisfies that probe so the API returns a sensible 200
instead of a 404.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.config import settings

router = APIRouter(prefix="/v1", tags=["Info"])


@router.get("/models", summary="List available models (OpenAI-compatible)")
def list_v1_models() -> dict:
    """OpenAI-compatible model listing.

    Returns the face recognition model(s) configured on this server.
    """
    return {
        "object": "list",
        "data": [
            {
                "id": settings.model_name,
                "object": "model",
                "created": 0,
                "owned_by": "face-recognition-api",
                "permission": [],
                "root": settings.model_name,
                "parent": None,
            }
        ],
    }