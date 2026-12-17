"""Transactional camera registry operations."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.exceptions import (
    CameraNotFoundError,
    DuplicateCameraError,
    InvalidCameraInputError,
)
from backend.app.core.security import CredentialCipher, ParsedRTSP, parse_rtsp_url
from backend.app.models.camera import Camera
from backend.app.schemas.camera import CameraCreate, CameraStatus, CameraUpdate

NAME_UNIQUE_INDEX = "uq_cameras_name_lower"


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _url_credentials(urls: tuple[ParsedRTSP, ...]) -> tuple[str, str] | None:
    """Extract one complete credential pair from provided RTSP URLs.

    Main and sub streams normally share one camera account. If both URLs carry
    credentials, they must agree. Partial userinfo is rejected so the encrypted
    payload always has a complete pair.
    """

    pairs = [(url.username, url.password) for url in urls if url.has_credentials]
    if not pairs:
        return None
    username, password = pairs[0]
    if username is None or password is None:
        raise InvalidCameraInputError(
            "RTSP URL credentials must include both a username and a password."
        )
    for other_username, other_password in pairs[1:]:
        if (other_username, other_password) != (username, password):
            raise InvalidCameraInputError(
                "Main and sub stream URLs must use the same credentials."
            )
    return username, password


def _explicit_credentials(payload: CameraCreate | CameraUpdate) -> tuple[str, str] | None:
    if payload.rtsp_username is None or payload.rtsp_password is None:
        return None
    return payload.rtsp_username, payload.rtsp_password.get_secret_value()


def _encrypt(cipher: CredentialCipher, credentials: tuple[str, str]) -> str:
    return cipher.encrypt(*credentials)


def _is_duplicate_name_error(exc: IntegrityError) -> bool:
    original = getattr(exc, "orig", None)
    diagnostics = getattr(original, "diag", None)
    constraint = getattr(diagnostics, "constraint_name", None)
    if constraint == NAME_UNIQUE_INDEX:
        return True
    return NAME_UNIQUE_INDEX in str(exc).lower()


async def _name_exists(
    session: AsyncSession, name: str, *, exclude_id: UUID | None = None
) -> bool:
    query = select(Camera.id).where(func.lower(Camera.name) == name.strip().lower())
    if exclude_id is not None:
        query = query.where(Camera.id != exclude_id)
    return (await session.scalar(query)) is not None


async def _ensure_unique_name(
    session: AsyncSession, name: str, *, exclude_id: UUID | None = None
) -> None:
    if await _name_exists(session, name, exclude_id=exclude_id):
        raise DuplicateCameraError()


async def _commit_or_duplicate(session: AsyncSession, camera: Camera) -> Camera:
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        if _is_duplicate_name_error(exc):
            raise DuplicateCameraError() from exc
        raise
    await session.refresh(camera)
    return camera


async def create_camera(
    session: AsyncSession, payload: CameraCreate, cipher: CredentialCipher
) -> Camera:
    """Register a new camera and return the persisted entity."""
    await _ensure_unique_name(session, payload.name)

    main = parse_rtsp_url(payload.rtsp_main_url)
    sub = parse_rtsp_url(payload.rtsp_sub_url) if payload.rtsp_sub_url else None
    url_credentials = _url_credentials((main, sub) if sub else (main,))
    explicit_credentials = _explicit_credentials(payload)

    if url_credentials and explicit_credentials:
        raise InvalidCameraInputError(
            "Provide RTSP credentials either in the stream URLs or in "
            "rtsp_username/rtsp_password, not both."
        )
    if payload.credential_ref and (url_credentials or explicit_credentials):
        raise InvalidCameraInputError(
            "Provide either local RTSP credentials or credential_ref, not both."
        )

    local_credentials = explicit_credentials or url_credentials
    camera = Camera(
        name=payload.name.strip(),
        description=payload.description,
        junction=payload.junction.strip(),
        latitude=payload.latitude,
        longitude=payload.longitude,
        rtsp_main_url=main.url,
        rtsp_sub_url=sub.url if sub else None,
        manufacturer=payload.manufacturer,
        model=payload.model,
        resolution=payload.resolution,
        frame_rate=payload.frame_rate,
        codec=payload.codec,
        installation_date=payload.installation_date,
        status=payload.status.value,
        encrypted_credentials=(
            _encrypt(cipher, local_credentials) if local_credentials else None
        ),
        credential_ref=payload.credential_ref,
    )
    session.add(camera)
    return await _commit_or_duplicate(session, camera)


async def list_cameras(
    session: AsyncSession,
    *,
    page: int,
    page_size: int,
    status: CameraStatus | None = None,
    junction: str | None = None,
    search: str | None = None,
) -> tuple[list[Camera], int, int]:
    """Return one page of cameras, total count and total pages."""
    filters = []
    if status is not None:
        filters.append(Camera.status == status.value)
    if junction:
        filters.append(Camera.junction == junction.strip())
    if search:
        escaped = _escape_like(search.strip())
        filters.append(Camera.name.ilike(f"%{escaped}%", escape="\\"))

    count_query = select(func.count()).select_from(Camera)
    list_query = select(Camera)
    if filters:
        count_query = count_query.where(*filters)
        list_query = list_query.where(*filters)

    total = int(await session.scalar(count_query) or 0)
    list_query = (
        list_query.order_by(Camera.created_at.desc(), Camera.id)
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    cameras = list((await session.scalars(list_query)).all())
    total_pages = (total + page_size - 1) // page_size if total else 0
    return cameras, total, total_pages


async def get_camera(session: AsyncSession, camera_id: UUID) -> Camera:
    camera = await session.get(Camera, camera_id)
    if camera is None:
        raise CameraNotFoundError()
    return camera


async def _get_camera_for_update(session: AsyncSession, camera_id: UUID) -> Camera:
    result = await session.execute(
        select(Camera).where(Camera.id == camera_id).with_for_update()
    )
    camera = result.scalar_one_or_none()
    if camera is None:
        raise CameraNotFoundError()
    return camera


async def update_camera(
    session: AsyncSession,
    camera_id: UUID,
    payload: CameraUpdate,
    cipher: CredentialCipher,
) -> Camera:
    """Apply a partial update with database-level name uniqueness."""
    camera = await _get_camera_for_update(session, camera_id)
    fields = payload.model_fields_set

    if "name" in fields and payload.name is not None:
        await _ensure_unique_name(session, payload.name, exclude_id=camera.id)
        camera.name = payload.name.strip()

    passive_fields = {
        "junction",
        "latitude",
        "longitude",
        "manufacturer",
        "model",
        "resolution",
        "frame_rate",
        "codec",
        "installation_date",
        "status",
        "description",
    }
    for field_name in passive_fields:
        if field_name not in fields:
            continue
        value = getattr(payload, field_name)
        if field_name == "junction" and value is not None:
            value = value.strip()
        if field_name == "status" and value is not None:
            value = value.value
        setattr(camera, field_name, value)

    urls: list[ParsedRTSP] = []
    if "rtsp_main_url" in fields and payload.rtsp_main_url is not None:
        main = parse_rtsp_url(payload.rtsp_main_url)
        camera.rtsp_main_url = main.url
        urls.append(main)
    if "rtsp_sub_url" in fields:
        if payload.rtsp_sub_url is None:
            camera.rtsp_sub_url = None
        else:
            sub = parse_rtsp_url(payload.rtsp_sub_url)
            camera.rtsp_sub_url = sub.url
            urls.append(sub)

    url_credentials = _url_credentials(tuple(urls))
    explicit_credentials = _explicit_credentials(payload)

    if payload.clear_credentials and url_credentials:
        raise InvalidCameraInputError(
            "clear_credentials cannot be combined with credentials embedded in stream URLs."
        )
    if explicit_credentials and url_credentials:
        raise InvalidCameraInputError(
            "Provide RTSP credentials either in the stream URLs or in "
            "rtsp_username/rtsp_password, not both."
        )
    if payload.credential_ref and (url_credentials or explicit_credentials):
        raise InvalidCameraInputError(
            "Provide either local RTSP credentials or credential_ref, not both."
        )

    if payload.clear_credentials:
        camera.encrypted_credentials = None
        camera.credential_ref = None
    elif explicit_credentials:
        camera.encrypted_credentials = _encrypt(cipher, explicit_credentials)
        camera.credential_ref = None
    elif url_credentials:
        camera.encrypted_credentials = _encrypt(cipher, url_credentials)
        camera.credential_ref = None
    elif "credential_ref" in fields:
        camera.credential_ref = payload.credential_ref
        if payload.credential_ref is not None:
            camera.encrypted_credentials = None

    return await _commit_or_duplicate(session, camera)


async def deactivate_camera(session: AsyncSession, camera_id: UUID) -> Camera:
    """Soft-delete/deactivate a camera by setting status to inactive."""
    camera = await _get_camera_for_update(session, camera_id)
    camera.status = CameraStatus.inactive.value
    return await _commit_or_duplicate(session, camera)
