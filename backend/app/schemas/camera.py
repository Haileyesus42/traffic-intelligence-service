"""Pydantic request and response contracts for the camera registry."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from backend.app.core.exceptions import InvalidCameraInputError
from backend.app.core.security import parse_rtsp_url


class CameraStatus(str, Enum):
    active = "active"
    inactive = "inactive"
    maintenance = "maintenance"
    offline = "offline"
    unknown = "unknown"


class CameraBase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    junction: str = Field(min_length=1, max_length=200)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    rtsp_main_url: str = Field(min_length=1, max_length=2048)
    rtsp_sub_url: str | None = Field(default=None, max_length=2048)
    manufacturer: str | None = Field(default=None, max_length=128)
    model: str | None = Field(default=None, max_length=128)
    resolution: str | None = Field(default=None, max_length=32)
    frame_rate: float | None = Field(default=None, gt=0, le=240)
    codec: str | None = Field(default=None, max_length=32)
    installation_date: date | None = None
    status: CameraStatus = CameraStatus.unknown

    @field_validator("rtsp_main_url", "rtsp_sub_url")
    @classmethod
    def validate_rtsp_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            parse_rtsp_url(value)
        except InvalidCameraInputError as exc:
            raise ValueError(str(exc)) from exc
        return value


class CameraCredentialInput(BaseModel):
    """Write-only RTSP credential fields.

    Credentials may be supplied here or embedded in an RTSP URL. The service
    strips URL userinfo before persistence. Passwords are held as Pydantic
    ``SecretStr`` values and are never included in API responses.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    rtsp_username: str | None = Field(
        default=None,
        max_length=128,
        json_schema_extra={"writeOnly": True},
    )
    rtsp_password: SecretStr | None = Field(
        default=None,
        json_schema_extra={"writeOnly": True},
    )
    credential_ref: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        json_schema_extra={"writeOnly": True},
        description=(
            "Reserved reference for a future secrets manager, for example "
            "vault://camera/123. It is never returned by the API."
        ),
    )

    @model_validator(mode="after")
    def validate_credential_shape(self) -> "CameraCredentialInput":
        has_username = self.rtsp_username is not None
        has_password = self.rtsp_password is not None
        if has_username != has_password:
            raise ValueError(
                "rtsp_username and rtsp_password must be supplied together when "
                "not embedded in the RTSP URL."
            )
        if self.credential_ref is not None and (has_username or has_password):
            raise ValueError(
                "Provide either rtsp_username/rtsp_password or credential_ref, not both."
            )
        return self


class CameraCreate(CameraBase, CameraCredentialInput):
    """Registration payload."""


class CameraUpdate(CameraCredentialInput):
    """Partial update payload.

    Optional metadata fields set to ``null`` are cleared. Required fields
    (name, junction, rtsp_main_url, status) may be omitted but may not be set
    to null.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    junction: str | None = Field(default=None, min_length=1, max_length=200)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    rtsp_main_url: str | None = Field(default=None, min_length=1, max_length=2048)
    rtsp_sub_url: str | None = Field(default=None, max_length=2048)
    manufacturer: str | None = Field(default=None, max_length=128)
    model: str | None = Field(default=None, max_length=128)
    resolution: str | None = Field(default=None, max_length=32)
    frame_rate: float | None = Field(default=None, gt=0, le=240)
    codec: str | None = Field(default=None, max_length=32)
    installation_date: date | None = None
    status: CameraStatus | None = None
    clear_credentials: bool = Field(
        default=False,
        json_schema_extra={"writeOnly": True},
        description="Remove stored local credentials and any credential_ref.",
    )

    @field_validator("rtsp_main_url", "rtsp_sub_url")
    @classmethod
    def validate_rtsp_url_update(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            parse_rtsp_url(value)
        except InvalidCameraInputError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @model_validator(mode="after")
    def validate_update(self) -> "CameraUpdate":
        non_nullable = {
            "name": self.name,
            "junction": self.junction,
            "rtsp_main_url": self.rtsp_main_url,
            "status": self.status,
        }
        for field_name, value in non_nullable.items():
            if field_name in self.model_fields_set and value is None:
                raise ValueError(f"{field_name} may not be null.")
        if self.clear_credentials and (
            self.rtsp_username is not None
            or self.rtsp_password is not None
            or self.credential_ref is not None
        ):
            raise ValueError(
                "clear_credentials cannot be combined with credential fields."
            )
        return self


class CameraRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    description: str | None
    junction: str
    latitude: float | None
    longitude: float | None
    rtsp_main_url: str
    rtsp_sub_url: str | None
    manufacturer: str | None
    model: str | None
    resolution: str | None
    frame_rate: float | None
    codec: str | None
    installation_date: date | None
    status: CameraStatus
    has_rtsp_credentials: bool
    created_at: datetime
    updated_at: datetime


class CameraListResponse(BaseModel):
    items: list[CameraRead]
    total: int = Field(ge=0)
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total_pages: int = Field(ge=0)
