"""Camera management, connection testing, live preview, and snapshots."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from sqlalchemy import delete, select

from app.api.deps import (
    AuthDep,
    AuthFlexibleDep,
    DbSession,
    ManagerDep,
    resolve_org_scope,
)
from app.config import settings
from app.database import SessionLocal
from app.models import Camera, DetectionLog, Organization
from app.schemas import (
    BrandInfo,
    BrandListResponse,
    CameraCreate,
    CameraListResponse,
    CameraOut,
    CameraTestRequest,
    CameraTestResponse,
    CameraToggleRequest,
    CameraUpdate,
)
from app.security import (
    AuthContext,
    decrypt_secret,
    encrypt_secret,
    rate_limit,
    require_api_key,
    require_api_key_flexible,
)
from app.services import storage
from app.services.camera_source import (
    display_camera_url,
    full_url_from_prepared,
    prepare_camera_source,
)
from app.services.rtsp_builder import SUPPORTED_BRANDS, source_type_from_brand
from app.services.video_source import frame_to_jpeg_base64, probe_source
from app.utils import mask_url, split_url_credentials
from app.workers.stream_manager import StreamManager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/cameras", tags=["Cameras"])

MJPEG_BOUNDARY = "frame"


def _to_out(camera: Camera, manager: StreamManager) -> CameraOut:
    runtime = manager.runtime(camera.id)
    return CameraOut(
        id=camera.id,
        organization_id=camera.organization_id,
        location_name=camera.location_name,
        brand=camera.brand,
        source_type=camera.source_type,  # type: ignore[arg-type]
        ip_address=camera.ip_address,
        port=camera.port,
        username=camera.username,
        device_index=camera.device_index,
        custom_rtsp_url=split_url_credentials(camera.rtsp_url)[0],
        rtsp_subtype=_camera_rtsp_subtype(camera),
        alert_on_unknown=camera.alert_on_unknown,
        is_active=camera.is_active,
        is_webcam=camera.source_type == "webcam",
        display_url=display_camera_url(camera),
        created_at=camera.created_at,
        status=runtime["status"],
        ai_status=runtime["ai_status"],
        ai_error=runtime["ai_error"],
        last_frame_at=runtime["last_frame_at"],
        last_error=runtime["last_error"],
        fps=runtime["fps"],
        reconnects=runtime["reconnects"],
        detected_faces=runtime["detected_faces"],
        stream_url=f"{settings.api_prefix}/cameras/{camera.id}/stream",
        snapshot_url=f"{settings.api_prefix}/cameras/{camera.id}/snapshot",
    )


def _camera_rtsp_subtype(camera: Camera) -> int:
    try:
        parsed = urlsplit(camera.rtsp_url)
        if camera.brand in {"IMOU", "DAHUA"}:
            return 0 if parse_qs(parsed.query).get("subtype") == ["0"] else 1
        if camera.brand == "HIKVISION" and parsed.path.endswith("/101"):
            return 0
    except ValueError:
        logger.warning("Could not infer RTSP subtype for camera %s", camera.id)
    return 1


def _get_camera_or_404(db, camera_id: int, auth: AuthContext) -> Camera:  # type: ignore[no-untyped-def]
    camera = db.get(Camera, camera_id)
    if camera is None or (not auth.is_admin and camera.organization_id != auth.organization_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found")
    return camera


def _assert_camera_access(camera_id: int, auth: AuthContext) -> None:
    """Check existence with a short-lived session.

    Streaming responses keep their request dependencies (and therefore a
    database session) alive until the client disconnects. Using a separate
    session here avoids holding one pooled connection per MJPEG viewer.
    """
    with SessionLocal() as session:
        camera = session.get(Camera, camera_id)
        if camera is None or (
            not auth.is_admin and camera.organization_id != auth.organization_id
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found"
            )


@router.get(
    "/brands",
    response_model=BrandListResponse,
    summary="List supported camera brands and required fields",
    dependencies=[Depends(require_api_key)],
)
def list_brands() -> BrandListResponse:
    required = {
        "IMOU": ["ip_address", "username", "password"],
        "TAPO": ["ip_address", "username", "password"],
        "HIKVISION": ["ip_address", "username", "password"],
        "DAHUA": ["ip_address", "username", "password"],
        "CUSTOM": ["custom_rtsp_url"],
        "HTTP": ["custom_rtsp_url"],
        "WEBCAM": ["device_index"],
        "IP_WEBCAM": ["ip_address"],
        "DROIDCAM": ["ip_address"],
    }
    examples = {
        "IMOU": "rtsp://user:pass@192.168.1.50:554/cam/realmonitor?channel=1&subtype=1",
        "TAPO": "rtsp://user:pass@192.168.1.51:554/stream2",
        "HIKVISION": "rtsp://user:pass@192.168.1.52:554/Streaming/Channels/102",
        "DAHUA": "rtsp://user:pass@192.168.1.53:554/cam/realmonitor?channel=1&subtype=1",
        "CUSTOM": "rtsp://camera.local:8554/live",
        "HTTP": "http://192.168.1.60:8080/video",
        "WEBCAM": "device:0 (laptop camera)",
        "IP_WEBCAM": "http://192.168.1.70:8080/video (Android IP Webcam)",
        "DROIDCAM": "http://192.168.1.70:4747/video (DroidCam)",
    }

    return BrandListResponse(
        items=[
            BrandInfo(
                brand=brand,
                source_type=source_type_from_brand(brand),  # type: ignore[arg-type]
                required_fields=required.get(brand, ["ip_address"]),
                example=examples.get(brand, ""),
            )
            for brand in SUPPORTED_BRANDS
        ],
        notes=[
            "The laptop and the phone must be on the same Wi-Fi/LAN network.",
            "Some routers enable AP isolation; disable it if the phone stream is unreachable.",
            "Use the sub-stream (IMOU subtype=1, Tapo stream2, Hikvision 102) for lower CPU usage.",
            "Passwords are encrypted at rest and never returned by the API.",
        ],
    )


@router.post(
    "/test-connection",
    response_model=CameraTestResponse,
    summary="Probe a camera and return a JPEG preview",
    dependencies=[
        Depends(require_api_key),
        Depends(rate_limit(30, 60, "cameras-test")),
    ],
)
async def test_connection(payload: CameraTestRequest) -> CameraTestResponse:
    try:
        prepared = prepare_camera_source(
            brand=payload.brand,
            source_type=payload.source_type,
            ip_address=payload.ip_address,
            username=payload.username,
            password=payload.password,
            custom_rtsp_url=payload.custom_rtsp_url,
            port=payload.port,
            device_index=payload.device_index,
            rtsp_subtype=payload.rtsp_subtype,
        )
        full_url = full_url_from_prepared(prepared)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    result = await run_in_threadpool(
        probe_source, full_url, int(payload.timeout_seconds * 1000)
    )

    preview = None
    if result.success and result.frame is not None:
        try:
            preview = frame_to_jpeg_base64(result.frame)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Preview encoding failed: %s", exc)

    return CameraTestResponse(
        success=result.success,
        message=result.message,
        resolved_url=mask_url(full_url),
        latency_ms=result.latency_ms,
        width=result.width,
        height=result.height,
        preview_base64=preview,
    )


@router.post(
    "",
    response_model=CameraOut,
    status_code=status.HTTP_201_CREATED,
    summary="Add a camera and start its AI worker immediately",
    dependencies=[
        Depends(require_api_key),
        Depends(rate_limit(20, 60, "cameras-create")),
    ],
)
async def create_camera(
    payload: CameraCreate,
    db: DbSession,
    manager: ManagerDep,
    auth: AuthDep,
) -> CameraOut:
    organization_id = resolve_org_scope(auth, payload.organization_id)
    # Validate organization_id if provided.  SECURITY organizations default to
    # alerting on unknown faces unless the client explicitly overrides it.
    alert_on_unknown = payload.alert_on_unknown
    if organization_id is not None:
        org = db.get(Organization, organization_id)
        if org is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Organization with id {organization_id} does not exist.",
            )
        if "alert_on_unknown" not in payload.model_fields_set:
            alert_on_unknown = org.category == "SECURITY"

    try:
        prepared = prepare_camera_source(
            brand=payload.brand,
            source_type=payload.source_type,
            ip_address=payload.ip_address,
            port=payload.port,
            username=payload.username,
            password=payload.password,
            custom_rtsp_url=payload.custom_rtsp_url,
            device_index=payload.device_index,
            rtsp_subtype=payload.rtsp_subtype,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    if len(prepared.base_url) > 1000:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Resolved camera URL is too long (maximum 1000 characters).",
        )

    if payload.verify_connection:
        full_url = full_url_from_prepared(prepared)
        probe = await run_in_threadpool(
            probe_source, full_url, settings.camera_open_timeout_ms
        )
        if not probe.success:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Connection verification failed: {probe.message}",
            )

    camera = Camera(
        organization_id=organization_id,
        location_name=payload.location_name.strip(),
        brand=payload.brand,
        source_type=prepared.source_type,
        ip_address=prepared.ip_address,
        port=prepared.port,
        username=prepared.username,
        password_encrypted=encrypt_secret(prepared.password),
        rtsp_url=prepared.base_url,
        device_index=prepared.device_index,
        alert_on_unknown=alert_on_unknown,
        is_active=payload.is_active,
    )

    try:
        db.add(camera)
        db.commit()
        db.refresh(camera)
    except Exception:
        db.rollback()
        logger.exception("Failed to save camera")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save the camera.",
        ) from None

    if camera.is_active:
        manager.start_camera(camera)

    logger.info(
        "Camera %s created (%s, %s)",
        camera.id,
        camera.location_name,
        display_camera_url(camera),
    )
    return _to_out(camera, manager)


@router.get(
    "",
    response_model=CameraListResponse,
    summary="List cameras with live worker status",
    dependencies=[Depends(require_api_key)],
)
def list_cameras(
    db: DbSession,
    manager: ManagerDep,
    auth: AuthDep,
    organization_id: Annotated[int | None, Query(ge=1)] = None,
) -> CameraListResponse:
    organization_id = resolve_org_scope(auth, organization_id)
    query = select(Camera)
    if organization_id is not None:
        query = query.where(Camera.organization_id == organization_id)
    cameras = db.execute(
        query.order_by(Camera.created_at.desc(), Camera.id.desc())
    ).scalars().all()
    return CameraListResponse(
        items=[_to_out(camera, manager) for camera in cameras],
        total=len(cameras),
    )


@router.get(
    "/{camera_id}",
    response_model=CameraOut,
    summary="Get one camera",
    dependencies=[Depends(require_api_key)],
)
def get_camera(camera_id: int, db: DbSession, manager: ManagerDep, auth: AuthDep) -> CameraOut:
    return _to_out(_get_camera_or_404(db, camera_id, auth), manager)


@router.patch(
    "/{camera_id}",
    response_model=CameraOut,
    summary="Update a camera's location or connection settings",
    dependencies=[Depends(require_api_key)],
)
async def update_camera(
    camera_id: int,
    payload: CameraUpdate,
    db: DbSession,
    manager: ManagerDep,
    auth: AuthDep,
) -> CameraOut:
    camera = _get_camera_or_404(db, camera_id, auth)
    fields = payload.model_fields_set
    if not fields or fields == {"verify_connection"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one camera field to update.",
        )
    if any(
        field in fields and getattr(payload, field) is None
        for field in ("location_name", "brand", "alert_on_unknown", "is_active")
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="location_name, brand, alert_on_unknown, and is_active cannot be null.",
        )

    connection_fields = {
        "brand",
        "source_type",
        "ip_address",
        "port",
        "username",
        "password",
        "custom_rtsp_url",
        "device_index",
        "rtsp_subtype",
    }
    prepared = None
    if fields.intersection(connection_fields) or payload.verify_connection:
        brand = payload.brand if payload.brand is not None else camera.brand
        try:
            prepared = prepare_camera_source(
                brand=brand,
                source_type=payload.source_type
                if "source_type" in fields
                else camera.source_type,
                ip_address=payload.ip_address
                if "ip_address" in fields
                else camera.ip_address,
                port=payload.port if "port" in fields else camera.port,
                username=payload.username if "username" in fields else camera.username,
                password=payload.password
                if "password" in fields
                else decrypt_secret(camera.password_encrypted),
                custom_rtsp_url=payload.custom_rtsp_url
                if "custom_rtsp_url" in fields
                else camera.rtsp_url,
                device_index=payload.device_index
                if "device_index" in fields
                else camera.device_index,
                rtsp_subtype=payload.rtsp_subtype
                if payload.rtsp_subtype is not None
                else _camera_rtsp_subtype(camera),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc

        if len(prepared.base_url) > 1000:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Resolved camera URL is too long (maximum 1000 characters).",
            )
        if payload.verify_connection:
            probe = await run_in_threadpool(
                probe_source,
                full_url_from_prepared(prepared),
                settings.camera_open_timeout_ms,
            )
            if not probe.success:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Connection verification failed: {probe.message}",
                )

    restart_worker = bool(
        fields.intersection(connection_fields)
        or {"location_name", "alert_on_unknown", "is_active"}.intersection(fields)
    )
    if restart_worker:
        manager.stop_camera(camera.id)

    if payload.location_name is not None:
        camera.location_name = payload.location_name.strip()
    if payload.alert_on_unknown is not None:
        camera.alert_on_unknown = payload.alert_on_unknown
    if payload.is_active is not None:
        camera.is_active = payload.is_active
    if prepared is not None and fields.intersection(connection_fields):
        camera.brand = payload.brand or camera.brand
        camera.source_type = prepared.source_type
        camera.ip_address = prepared.ip_address
        camera.port = prepared.port
        camera.username = prepared.username
        camera.password_encrypted = encrypt_secret(prepared.password)
        camera.rtsp_url = prepared.base_url
        camera.device_index = prepared.device_index

    try:
        db.commit()
        db.refresh(camera)
    except Exception:
        db.rollback()
        logger.exception("Failed to update camera %s", camera_id)
        if restart_worker:
            db.refresh(camera)
            if camera.is_active:
                manager.start_camera(camera)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not update the camera.",
        ) from None

    if restart_worker and camera.is_active:
        manager.start_camera(camera)

    logger.info("Camera %s updated", camera.id)
    return _to_out(camera, manager)


@router.patch(
    "/{camera_id}/toggle",
    response_model=CameraOut,
    summary="Enable or disable AI processing for a camera",
    dependencies=[Depends(require_api_key)],
)
def toggle_camera(
    camera_id: int,
    db: DbSession,
    manager: ManagerDep,
    auth: AuthDep,
    payload: Annotated[CameraToggleRequest | None, Body()] = None,
) -> CameraOut:
    camera = _get_camera_or_404(db, camera_id, auth)
    requested = payload.is_active if payload is not None else None
    camera.is_active = (not camera.is_active) if requested is None else bool(requested)

    try:
        db.commit()
        db.refresh(camera)
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not update the camera.",
        ) from None

    if camera.is_active:
        manager.start_camera(camera)
    else:
        manager.stop_camera(camera.id)

    return _to_out(camera, manager)


@router.post(
    "/{camera_id}/restart",
    response_model=CameraOut,
    summary="Restart a camera worker (useful after changing Wi-Fi)",
    dependencies=[Depends(require_api_key)],
)
def restart_camera(camera_id: int, db: DbSession, manager: ManagerDep, auth: AuthDep) -> CameraOut:
    camera = _get_camera_or_404(db, camera_id, auth)
    if not camera.is_active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Camera is inactive. Enable it first with PATCH /toggle.",
        )
    manager.stop_camera(camera.id)
    manager.start_camera(camera)
    return _to_out(camera, manager)


@router.delete(
    "/{camera_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a camera and its detection history",
    dependencies=[Depends(require_api_key)],
)
def delete_camera(camera_id: int, db: DbSession, manager: ManagerDep, auth: AuthDep) -> Response:
    camera = _get_camera_or_404(db, camera_id, auth)
    manager.remove_camera(camera.id)

    try:
        # Delete history explicitly: databases migrated from the single-tenant
        # schema may not have the ON DELETE CASCADE constraint yet.
        db.execute(delete(DetectionLog).where(DetectionLog.camera_id == camera.id))
        db.delete(camera)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to delete camera %s", camera_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not delete the camera.",
        ) from None

    storage.delete_camera_snapshots(camera_id)
    logger.info("Camera %s deleted", camera_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{camera_id}/stream",
    summary="MJPEG live preview with bounding boxes",
    dependencies=[Depends(require_api_key_flexible)],
    response_class=StreamingResponse,
)
async def stream_camera(
    camera_id: int,
    request: Request,
    manager: ManagerDep,
    auth: AuthFlexibleDep,
) -> StreamingResponse:
    _assert_camera_access(camera_id, auth)
    if not manager.is_streaming(camera_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Camera is not streaming. Check that it is active and online.",
        )

    manager.add_watcher(camera_id)
    interval = 1.0 / max(1, min(30, settings.stream_jpeg_fps))

    async def frames():
        try:
            while True:
                if await request.is_disconnected():
                    break
                jpeg = manager.latest_jpeg(camera_id)
                if jpeg:
                    yield (
                        b"--" + MJPEG_BOUNDARY.encode() + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                        + jpeg + b"\r\n"
                    )
                await asyncio.sleep(interval)
        finally:
            manager.remove_watcher(camera_id)

    return StreamingResponse(
        frames(),
        media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/{camera_id}/snapshot",
    summary="Latest JPEG frame with overlays",
    dependencies=[Depends(require_api_key_flexible)],
)
async def snapshot_camera(
    camera_id: int,
    manager: ManagerDep,
    auth: AuthFlexibleDep,
    timeout: Annotated[float, Query(ge=0.5, le=10.0)] = 3.0,
) -> Response:
    _assert_camera_access(camera_id, auth)
    if not manager.is_streaming(camera_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Camera is not streaming. Check that it is active and online.",
        )

    jpeg = await run_in_threadpool(manager.wait_for_jpeg, camera_id, timeout)
    if jpeg is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No frame is available yet. Try again in a moment.",
        )

    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )
