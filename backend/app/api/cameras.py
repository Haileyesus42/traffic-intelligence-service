"""Camera registry HTTP endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.deps import get_camera_cipher
from backend.app.core.database import get_db
from backend.app.core.security import CredentialCipher
from backend.app.schemas.camera import (
    CameraCreate,
    CameraListResponse,
    CameraRead,
    CameraStatus,
    CameraUpdate,
)
from backend.app.schemas.common import ErrorResponse
from backend.app.services import camera_service

router = APIRouter(prefix="/cameras", tags=["cameras"])

ERROR_RESPONSES = {
    404: {"model": ErrorResponse, "description": "Camera not found"},
    409: {"model": ErrorResponse, "description": "Duplicate camera name"},
    422: {"model": ErrorResponse, "description": "Validation error"},
}


@router.post(
    "",
    response_model=CameraRead,
    status_code=status.HTTP_201_CREATED,
    summary="Register a camera",
    description=(
        "Register camera metadata and RTSP URLs. Embedded RTSP credentials are "
        "removed from the stored URL and encrypted; they are never returned."
    ),
    responses=ERROR_RESPONSES,
)
async def register_camera(
    payload: CameraCreate,
    request: Request,
    response: Response,
    session: AsyncSession = Depends(get_db),
    cipher: CredentialCipher = Depends(get_camera_cipher),
) -> CameraRead:
    camera = await camera_service.create_camera(session, payload, cipher)
    location = request.url_for("get_camera", camera_id=str(camera.id)).path
    response.headers["Location"] = location
    return CameraRead.model_validate(camera)


@router.get(
    "",
    response_model=CameraListResponse,
    summary="List cameras",
    description=(
        "Return a paginated, newest-first camera list. Optional filters narrow "
        "the result by operational status, junction and a case-insensitive name search."
    ),
)
async def list_cameras(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status_filter: CameraStatus | None = Query(
        default=None,
        alias="status",
        description="Filter by operational status",
    ),
    junction: str | None = Query(default=None, min_length=1, max_length=200),
    search: str | None = Query(
        default=None,
        min_length=1,
        max_length=200,
        description="Case-insensitive partial match on camera name",
    ),
    session: AsyncSession = Depends(get_db),
) -> CameraListResponse:
    cameras, total, total_pages = await camera_service.list_cameras(
        session,
        page=page,
        page_size=page_size,
        status=status_filter,
        junction=junction,
        search=search,
    )
    return CameraListResponse(
        items=[CameraRead.model_validate(camera) for camera in cameras],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get(
    "/{camera_id}",
    response_model=CameraRead,
    summary="Get a camera",
    responses=ERROR_RESPONSES,
)
async def get_camera(
    camera_id: UUID,
    session: AsyncSession = Depends(get_db),
) -> CameraRead:
    camera = await camera_service.get_camera(session, camera_id)
    return CameraRead.model_validate(camera)


@router.patch(
    "/{camera_id}",
    response_model=CameraRead,
    summary="Update a camera",
    description=(
        "Partially update camera metadata. Optional fields set to null are cleared; "
        "required fields may be omitted but cannot be set to null. RTSP credentials "
        "can be rotated via credential fields or URL userinfo, but are never returned."
    ),
    responses=ERROR_RESPONSES,
)
async def update_camera(
    camera_id: UUID,
    payload: CameraUpdate,
    session: AsyncSession = Depends(get_db),
    cipher: CredentialCipher = Depends(get_camera_cipher),
) -> CameraRead:
    camera = await camera_service.update_camera(session, camera_id, payload, cipher)
    return CameraRead.model_validate(camera)


@router.delete(
    "/{camera_id}",
    response_model=CameraRead,
    summary="Deactivate a camera",
    description=(
        "Soft-delete the camera by setting its operational status to inactive. "
        "The row remains available for audit and can be reactivated with PATCH."
    ),
    responses=ERROR_RESPONSES,
)
async def deactivate_camera(
    camera_id: UUID,
    session: AsyncSession = Depends(get_db),
) -> CameraRead:
    camera = await camera_service.deactivate_camera(session, camera_id)
    return CameraRead.model_validate(camera)
