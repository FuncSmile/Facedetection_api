"""FastAPI entry point and application lifespan."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select

from app.api import activities, cameras, courses, health, logs, users
from app.config import settings
from app.database import SessionLocal, init_db
from app.middleware import RequestSizeLimitMiddleware, SecurityHeadersMiddleware
from app.models import Camera
from app.schemas import ApiInfoResponse, HealthResponse
from app.services.event_dispatcher import get_event_dispatcher
from app.services.face_engine import get_face_engine
from app.workers.stream_manager import StreamManager

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.DEBUG if settings.debug else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    logging.getLogger("app").setLevel(logging.DEBUG if settings.debug else logging.INFO)
    # Reduce noisy TensorFlow/DeepFace startup logs.
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    logging.getLogger("deepface").setLevel(logging.INFO)


def _warn_insecure_defaults() -> None:
    if settings.is_production:
        if not settings.api_key.strip():
            logger.warning("API_KEY is empty. All API endpoints are publicly accessible.")
        if settings.secret_key == "change-me-before-production" and not settings.fernet_key:
            logger.warning(
                "SECRET_KEY is still the default. Set SECRET_KEY and FERNET_KEY before production."
            )
        if settings.cors_origin_list == ["*"]:
            logger.warning("CORS is open to every origin. Set CORS_ORIGINS for production.")
    elif not settings.api_key.strip():
        logger.info("Development mode: API key authentication is disabled (API_KEY is empty).")


def _start_warmup(engine) -> None:  # type: ignore[no-untyped-def]
    def run() -> None:
        try:
            engine.warmup()
        except Exception:  # noqa: BLE001 - already logged; health exposes the error
            pass

    threading.Thread(target=run, name="face-warmup", daemon=True).start()


@asynccontextmanager
async def lifespan(app: FastAPI):
    _configure_logging()
    settings.ensure_directories()
    _warn_insecure_defaults()

    init_db()
    engine = get_face_engine()
    manager = StreamManager(engine)
    dispatcher = get_event_dispatcher()
    dispatcher.start()

    app.state.face_engine = engine
    app.state.stream_manager = manager
    app.state.event_dispatcher = dispatcher
    app.state.settings = settings

    with SessionLocal() as db:
        stats = engine.store.reload(db)
        cameras_list = db.execute(select(Camera).order_by(Camera.id)).scalars().all()

    logger.info(
        "Face cache: %s embeddings for %s users (dimension=%s)",
        stats["embeddings"],
        stats["users"],
        stats["dimension"],
    )

    if settings.warmup_on_startup:
        _start_warmup(engine)
    else:
        logger.info("Startup warmup disabled; models load on the first frame.")

    manager.sync(list(cameras_list))
    logger.info(
        "%s v%s started in %s mode. Docs: %s",
        settings.app_name,
        settings.app_version,
        settings.environment,
        settings.docs_url,
    )

    try:
        yield
    finally:
        manager.shutdown()
        logger.info("Application shutdown complete")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "REST API and real-time AI worker for multi-camera face recognition. "
        "Supports RTSP CCTV (IMOU, Tapo, Hikvision, Dahua), phone IP-camera apps, "
        "and local laptop webcams.\n\n"
        "Authenticate with the `X-API-Key` header (or `Authorization: Bearer <key>`). "
        "MJPEG/snapshot endpoints additionally accept `?api_key=` for browser `<img>` tags."
    ),
    lifespan=lifespan,
    docs_url=settings.docs_url,
    openapi_url=settings.openapi_url,
    debug=False,
    swagger_ui_parameters={"persistAuthorization": True},
    openapi_tags=[
        {"name": "Users", "description": "Profiles and multi-pose face enrollment."},
        {"name": "Cameras", "description": "Camera CRUD, connection probes, live MJPEG."},
        {"name": "Courses", "description": "Course and learning focus management."},
        {"name": "Student Activities", "description": "Student learning activity reports."},
        {"name": "Detection Logs", "description": "History, statistics, snapshots."},
        {"name": "Health", "description": "Liveness and AI worker readiness."},
        {"name": "Info", "description": "Service metadata."},
    ],
    contact={"name": "Coding Bee Face Recognition"},
    license_info={"name": "Academic / Research Use"},
)

# Middleware order: the last added runs first.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)
app.add_middleware(RequestSizeLimitMiddleware, max_bytes=settings.max_request_bytes)
app.add_middleware(SecurityHeadersMiddleware)

if settings.trusted_host_list != ["*"]:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_host_list)

# Never let a malformed API_PREFIX crash the app at import time: FastAPI
# requires either an empty prefix or one that starts with "/".
API_PREFIX = (settings.api_prefix or "").strip()
if API_PREFIX and not API_PREFIX.startswith("/"):
    API_PREFIX = f"/{API_PREFIX}"
API_PREFIX = "" if API_PREFIX == "/" else API_PREFIX.rstrip("/")

app.include_router(users.router, prefix=API_PREFIX)
app.include_router(cameras.router, prefix=API_PREFIX)
app.include_router(courses.router, prefix=API_PREFIX)
app.include_router(activities.router, prefix=API_PREFIX)
app.include_router(logs.router, prefix=API_PREFIX)
app.include_router(health.router, prefix=API_PREFIX)

# Convenience probe for container/orchestrator health checks (not in OpenAPI).
app.add_api_route(
    "/health",
    health.health_check,
    methods=["GET"],
    include_in_schema=False,
    response_model=HealthResponse,
    tags=["Health"],
)


@app.get("/", response_model=ApiInfoResponse, tags=["Info"], summary="Service information")
def root() -> ApiInfoResponse:
    prefix = API_PREFIX
    return ApiInfoResponse(
        name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        docs_url=settings.docs_url,
        openapi_url=settings.openapi_url,
        api_prefix=prefix,
        authentication=(
            "X-API-Key header required"
            if settings.api_key.strip()
            else "disabled (development)"
        ),
        endpoints={
            "docs": settings.docs_url or "",
            "health": f"{prefix}/health",
            "register_user": f"{prefix}/users/register",
            "list_users": f"{prefix}/users",
            "list_cameras": f"{prefix}/cameras",
            "test_camera": f"{prefix}/cameras/test-connection",
            "courses": f"{prefix}/courses",
            "activities": f"{prefix}/activities",
            "logs": f"{prefix}/logs",
            "stats": f"{prefix}/logs/stats",
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )