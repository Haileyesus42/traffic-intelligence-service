"""Device Abstraction Layer contracts.

A real Meta Wearables Device Access Toolkit adapter and the mock device should
both implement these protocols. The application only depends on this boundary.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .models import (
    ConnectionState,
    DeviceInfo,
    DeviceStatus,
    Frame,
    Permission,
    PermissionState,
)


@runtime_checkable
class VisionFrameSource(Protocol):
    """Hardware-aware boundary for producing a still frame."""

    def capture_frame(self) -> Frame:
        ...


@runtime_checkable
class WearableDevice(VisionFrameSource, Protocol):
    """Connection, permission, status and capture surface for a wearable device."""

    @property
    def info(self) -> DeviceInfo:
        ...

    @property
    def connection_state(self) -> ConnectionState:
        ...

    def connect(self) -> None:
        ...

    def disconnect(self) -> None:
        ...

    def status(self) -> DeviceStatus:
        ...

    def request_permission(self, permission: Permission) -> PermissionState:
        ...
