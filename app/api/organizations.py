"""Organization (tenant) CRUD endpoints."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import delete, func, or_, select, update

from app.api.deps import AuthDep, DbSession, ManagerDep, ensure_org_access, require_admin
from app.models import (
    ORGANIZATION_CATEGORIES,
    Camera,
    DetectionLog,
    FaceEmbedding,
    Organization,
    User,
)
from app.schemas import (
    OrganizationApiKeyOut,
    OrganizationCreate,
    OrganizationDetailOut,
    OrganizationListResponse,
    OrganizationOut,
    OrganizationUpdate,
)
from app.security import AuthContext, generate_organization_api_key, require_api_key
from app.services import storage

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/organizations", tags=["Organizations"])


def _org_or_404(db, org_id: int, auth: AuthContext) -> Organization:  # type: ignore[no-untyped-def]
    org = db.get(Organization, org_id)
    if org is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Organization not found",
        )
    ensure_org_access(auth, org.id)
    return org


def _to_out(org: Organization, user_count: int = 0, camera_count: int = 0) -> OrganizationOut:
    return OrganizationOut(
        id=org.id,
        name=org.name,
        category=org.category,
        webhook_url=org.webhook_url,
        user_count=user_count,
        camera_count=camera_count,
        api_key_set=bool(org.api_key_hash),
        api_key_hint=org.api_key_hint,
        created_at=org.created_at,
    )


@router.post(
    "",
    response_model=OrganizationOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create an organization",
    dependencies=[Depends(require_api_key)],
)
def create_organization(
    payload: OrganizationCreate,
    db: DbSession,
    manager: ManagerDep,
    auth: AuthDep,
) -> OrganizationOut:
    require_admin(auth)
    org = Organization(
        name=payload.name.strip(),
        category=payload.category,
        webhook_url=(payload.webhook_url or "").strip() or None,
    )
    try:
        db.add(org)
        db.commit()
        db.refresh(org)
    except Exception:
        db.rollback()
        logger.exception("Failed to create organization")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not create the organization.",
        ) from None

    manager.refresh_org_webhooks()
    logger.info("Organization %s (%s) created [%s]", org.id, org.name, org.category)
    return _to_out(org)


@router.get(
    "",
    response_model=OrganizationListResponse,
    summary="List organizations",
    dependencies=[Depends(require_api_key)],
)
def list_organizations(
    db: DbSession,
    auth: AuthDep,
    category: Annotated[str | None, Query(max_length=32)] = None,
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> OrganizationListResponse:
    filters = []
    if not auth.is_admin:
        # Tenant keys only ever see their own organization.
        filters.append(Organization.id == auth.organization_id)
    if category:
        upper = category.strip().upper()
        if upper not in ORGANIZATION_CATEGORIES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid category. Choose from: {', '.join(ORGANIZATION_CATEGORIES)}",
            )
        filters.append(Organization.category == upper)

    total = db.scalar(select(func.count(Organization.id)).where(*filters)) or 0

    # Correlated subqueries avoid the users × cameras cartesian product that a
    # double outer join would create for organizations with many children.
    user_count = (
        select(func.count(User.id))
        .where(User.organization_id == Organization.id)
        .correlate(Organization)
        .scalar_subquery()
    )
    camera_count = (
        select(func.count(Camera.id))
        .where(Camera.organization_id == Organization.id)
        .correlate(Organization)
        .scalar_subquery()
    )

    rows = db.execute(
        select(
            Organization,
            user_count.label("user_count"),
            camera_count.label("camera_count"),
        )
        .where(*filters)
        .order_by(Organization.created_at.desc(), Organization.id.desc())
        .offset(skip)
        .limit(limit),
    ).all()

    return OrganizationListResponse(
        items=[_to_out(org, int(uc), int(cc)) for org, uc, cc in rows],
        total=int(total),
        skip=skip,
        limit=limit,
    )


@router.get(
    "/{org_id}",
    response_model=OrganizationDetailOut,
    summary="Get an organization with counts",
    dependencies=[Depends(require_api_key)],
)
def get_organization(org_id: int, db: DbSession, auth: AuthDep) -> OrganizationDetailOut:
    org = _org_or_404(db, org_id, auth)
    user_count = db.scalar(
        select(func.count(User.id)).where(User.organization_id == org.id),
    ) or 0
    camera_count = db.scalar(
        select(func.count(Camera.id)).where(Camera.organization_id == org.id),
    ) or 0
    return OrganizationDetailOut(
        **_to_out(org, int(user_count), int(camera_count)).model_dump(),
    )


@router.patch(
    "/{org_id}",
    response_model=OrganizationOut,
    summary="Update an organization",
    dependencies=[Depends(require_api_key)],
)
def update_organization(
    org_id: int,
    payload: OrganizationUpdate,
    db: DbSession,
    manager: ManagerDep,
    auth: AuthDep,
) -> OrganizationOut:
    org = _org_or_404(db, org_id, auth)

    fields = payload.model_fields_set
    if not fields:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Provide at least one field to update.",
        )
    if any(field in fields and getattr(payload, field) is None for field in ("name", "category")):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="name and category cannot be null.",
        )

    if payload.name is not None:
        org.name = payload.name.strip()
    if payload.category is not None:
        org.category = payload.category
    # ``model_fields_set`` distinguishes an omitted field from an explicit
    # ``null``/empty value, so clients can clear a webhook URL.
    if "webhook_url" in payload.model_fields_set:
        org.webhook_url = (payload.webhook_url or "").strip() or None

    try:
        db.commit()
        db.refresh(org)
    except Exception:
        db.rollback()
        logger.exception("Failed to update organization %s", org_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not update the organization.",
        ) from None

    manager.refresh_org_webhooks()
    logger.info("Organization %s updated", org.id)
    return _to_out(org)


@router.post(
    "/{org_id}/api-key",
    response_model=OrganizationApiKeyOut,
    summary="Generate or rotate the API key for one tenant",
    dependencies=[Depends(require_api_key)],
)
def rotate_organization_api_key(
    org_id: int, db: DbSession, auth: AuthDep
) -> OrganizationApiKeyOut:
    """Issue a new tenant key. The previous key stops working immediately.

    Only the global administrator key may manage tenant credentials; a tenant
    cannot mint keys for itself or for another organization.
    """
    require_admin(auth)
    org = _org_or_404(db, org_id, auth)

    plaintext, digest, hint = generate_organization_api_key(org.id)
    org.api_key_hash = digest
    org.api_key_hint = hint
    try:
        db.commit()
        db.refresh(org)
    except Exception:
        db.rollback()
        logger.exception("Failed to rotate API key for organization %s", org_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not generate the tenant API key.",
        ) from None

    logger.info("API key rotated for organization %s", org.id)
    return OrganizationApiKeyOut(
        organization_id=org.id,
        api_key=plaintext,
        api_key_hint=hint,
    )


@router.delete(
    "/{org_id}/api-key",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke the API key for one tenant",
    dependencies=[Depends(require_api_key)],
)
def revoke_organization_api_key(
    org_id: int, db: DbSession, auth: AuthDep
) -> Response:
    require_admin(auth)
    org = _org_or_404(db, org_id, auth)

    org.api_key_hash = None
    org.api_key_hint = None
    try:
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to revoke API key for organization %s", org_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not revoke the tenant API key.",
        ) from None

    logger.info("API key revoked for organization %s", org.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete(
    "/{org_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an organization and all its data",
    dependencies=[Depends(require_api_key)],
)
def delete_organization(org_id: int, db: DbSession, manager: ManagerDep, auth: AuthDep) -> Response:
    require_admin(auth)
    org = _org_or_404(db, org_id, auth)

    cameras = db.execute(
        select(Camera).where(Camera.organization_id == org.id)
    ).scalars().all()
    camera_ids = [int(camera.id) for camera in cameras]
    user_ids = list(
        db.scalars(select(User.id).where(User.organization_id == org.id)).all()
    )

    # Stop workers before removing their rows.  Otherwise a running worker
    # keeps reconnecting to a camera that no longer exists and keeps trying to
    # insert detection logs that violate the foreign key.
    for camera_id in camera_ids:
        manager.remove_camera(camera_id)

    try:
        log_filter = DetectionLog.organization_id == org.id
        if camera_ids:
            log_filter = or_(log_filter, DetectionLog.camera_id.in_(camera_ids))
        db.execute(delete(DetectionLog).where(log_filter))

        if user_ids:
            # Legacy tables created before this feature may not have ON DELETE
            # SET NULL, so detach detection history explicitly.
            db.execute(
                update(DetectionLog)
                .where(DetectionLog.user_id.in_(user_ids))
                .values(user_id=None)
            )
            db.execute(delete(FaceEmbedding).where(FaceEmbedding.user_id.in_(user_ids)))
            db.execute(delete(User).where(User.id.in_(user_ids)))

        db.execute(delete(Camera).where(Camera.organization_id == org.id))
        db.execute(delete(Organization).where(Organization.id == org.id))
        db.commit()
    except Exception:
        db.rollback()
        for camera in cameras:
            if camera.is_active:
                manager.start_camera(camera)
        logger.exception("Failed to delete organization %s", org_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not delete the organization.",
        ) from None

    for camera_id in camera_ids:
        storage.delete_camera_snapshots(camera_id)
    for user_id in user_ids:
        storage.delete_enrollment_directory(user_id)

    manager.refresh_org_webhooks()
    logger.info("Organization %s deleted", org_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
