"""Data models for simulated wearables and captured frames."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from app.vision.models import VisionResult


class ConnectionState(StrEnum):
    DISCONNECTED = "disconnected"
    CONNECTED = "connected"


class Permission(StrEnum):
    CAMERA = "camera"
    LOCATION = "location"
    MICROPHONE = "microphone"


class PermissionState(StrEnum):
    NOT_REQUESTED = "not_requested"
    DENIED = "denied"
    GRANTED = "granted"


class DeviceInfo(BaseModel):
    device_id: str
    manufacturer: str
    model: str
    firmware_version: str
    hardware_version: str


class DeviceStatus(BaseModel):
    info: DeviceInfo
    connection_state: ConnectionState
    battery_percent: int = Field(ge=0, le=100)
    storage_free_mb: float = Field(ge=0)
    temperature_c: float
    is_wearing: bool
    permissions: dict[Permission, PermissionState]


class FrameMetadata(BaseModel):
    device_id: str
    model: str
    firmware_version: str
    captured_at: datetime
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    format: str
    size_bytes: int = Field(ge=1)
    battery_percent: int = Field(ge=0, le=100)

    @property
    def media_type(self) -> str:
        return {
            "JPEG": "image/jpeg",
            "JPG": "image/jpeg",
            "PNG": "image/png",
            "WEBP": "image/webp",
        }.get(self.format.upper(), "application/octet-stream")

    def to_context_text(self) -> str:
        """Compact metadata string sent with the frame to the vision service."""
        return (
            "Wearable capture metadata: "
            f"device_id={self.device_id}; model={self.model}; "
            f"captured_at={self.captured_at.isoformat()}; "
            f"resolution={self.width}x{self.height}; "
            f"format={self.format}; size_bytes={self.size_bytes}; "
            f"battery={self.battery_percent}%; firmware={self.firmware_version}"
        )


@dataclass(frozen=True)
class CameraCapture:
    """Raw output of the mock camera before device metadata is added."""

    image: bytes
    width: int
    height: int
    format: str
    captured_at: datetime


@dataclass(frozen=True)
class Frame:
    """A captured frame: image bytes plus device/capture metadata."""

    image: bytes
    metadata: FrameMetadata


class SessionResult(BaseModel):
    frame_metadata: FrameMetadata
    vision_result: VisionResult
    device_status: DeviceStatus
