"""Tests for the mock glasses device and its state machine."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO

import pytest
from PIL import Image

from app.wearables.camera import MockCamera
from app.wearables.device import VisionFrameSource, WearableDevice
from app.wearables.errors import (
    DeviceNotConnectedError,
    DeviceUnavailableError,
    PermissionDeniedError,
)
from app.wearables.mock_device import MockGlassesDevice
from app.wearables.models import ConnectionState, Permission, PermissionState

FIXED_TIME = datetime(2026, 12, 17, 9, 30, tzinfo=timezone.utc)


def png_bytes(size: tuple[int, int] = (40, 30)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, (30, 80, 160)).save(buffer, format="PNG")
    return buffer.getvalue()


def make_device(**kwargs) -> MockGlassesDevice:
    camera = MockCamera(images=[png_bytes()], clock=lambda: FIXED_TIME)
    return MockGlassesDevice(camera=camera, **kwargs)


def test_device_implements_the_device_abstraction_layer() -> None:
    device = make_device()
    assert isinstance(device, WearableDevice)
    assert isinstance(device, VisionFrameSource)


def test_device_starts_disconnected_and_requires_connection() -> None:
    device = make_device()

    assert device.connection_state == ConnectionState.DISCONNECTED
    with pytest.raises(DeviceNotConnectedError):
        device.capture_frame()

    device.connect()
    assert device.connection_state == ConnectionState.CONNECTED

    device.disconnect()
    assert device.connection_state == ConnectionState.DISCONNECTED


def test_camera_permission_is_required_before_capture() -> None:
    device = make_device(auto_grant_permissions=False)
    device.connect()

    assert device.request_permission(Permission.CAMERA) == PermissionState.DENIED
    with pytest.raises(PermissionDeniedError):
        device.capture_frame()

    device.set_permission(Permission.CAMERA, PermissionState.GRANTED)
    frame = device.capture_frame()
    assert frame.image


def test_successful_capture_returns_metadata_and_drains_status() -> None:
    device = make_device(battery_percent=80, storage_free_mb=10.0)
    device.connect()
    assert device.request_permission(Permission.CAMERA) == PermissionState.GRANTED

    frame = device.capture_frame()

    assert frame.metadata.device_id == "mock-glasses-001"
    assert frame.metadata.model == "Mock Ray-Ban Meta"
    assert frame.metadata.captured_at == FIXED_TIME
    assert (frame.metadata.width, frame.metadata.height) == (40, 30)
    assert frame.metadata.format == "PNG"
    assert frame.metadata.size_bytes == len(frame.image)
    assert frame.metadata.battery_percent == 80
    assert "device_id=mock-glasses-001" in frame.metadata.to_context_text()

    status = device.status()
    assert status.connection_state == ConnectionState.CONNECTED
    assert status.battery_percent == 79
    assert status.storage_free_mb < 10.0
    assert status.permissions[Permission.CAMERA] == PermissionState.GRANTED


def test_disconnect_keeps_permissions_but_blocks_capture() -> None:
    device = make_device()
    device.connect()
    device.request_permission(Permission.CAMERA)
    device.disconnect()

    assert device.status().permissions[Permission.CAMERA] == PermissionState.GRANTED
    with pytest.raises(DeviceNotConnectedError):
        device.capture_frame()


def test_empty_battery_and_storage_block_capture() -> None:
    device = make_device(battery_percent=0)
    device.connect()
    device.request_permission(Permission.CAMERA)
    with pytest.raises(DeviceUnavailableError):
        device.capture_frame()

    device = make_device(storage_free_mb=0)
    device.connect()
    device.request_permission(Permission.CAMERA)
    with pytest.raises(DeviceUnavailableError):
        device.capture_frame()


def test_status_can_be_simulated_manually() -> None:
    device = make_device()
    status = device.update_status(
        battery_percent=12,
        storage_free_mb=3.5,
        temperature_c=41.0,
        is_wearing=False,
    )

    assert status.battery_percent == 12
    assert status.storage_free_mb == 3.5
    assert status.temperature_c == 41.0
    assert status.is_wearing is False

    with pytest.raises(ValueError):
        device.update_status(battery_percent=101)
