"""Mock Meta-style glasses implementing the Device Abstraction Layer."""

from __future__ import annotations

from .camera import MockCamera
from .errors import (
    DeviceNotConnectedError,
    DeviceUnavailableError,
    PermissionDeniedError,
)
from .models import (
    ConnectionState,
    DeviceInfo,
    DeviceStatus,
    Frame,
    FrameMetadata,
    Permission,
    PermissionState,
)


class MockGlassesDevice:
    """A software-only glasses device.

    It simulates connection state, permission prompts, battery/storage/thermal
    status, and camera capture. A real Meta DAT adapter can replace it without
    changing the session or transport layers.
    """

    def __init__(
        self,
        *,
        camera: MockCamera | None = None,
        device_id: str = "mock-glasses-001",
        manufacturer: str = "Umojee Mock Devices",
        model: str = "Mock Ray-Ban Meta",
        firmware_version: str = "1.0.0",
        hardware_version: str = "mock-rev-a",
        battery_percent: int = 85,
        storage_free_mb: float = 1024.0,
        temperature_c: float = 31.0,
        is_wearing: bool = True,
        auto_grant_permissions: bool = True,
        battery_drain_per_capture: int = 1,
    ) -> None:
        if not 0 <= battery_percent <= 100:
            raise ValueError("battery_percent must be between 0 and 100")
        if storage_free_mb < 0:
            raise ValueError("storage_free_mb must not be negative")
        if battery_drain_per_capture < 0:
            raise ValueError("battery_drain_per_capture must not be negative")
        self._camera = camera or MockCamera()
        self._info = DeviceInfo(
            device_id=device_id,
            manufacturer=manufacturer,
            model=model,
            firmware_version=firmware_version,
            hardware_version=hardware_version,
        )
        self._connection_state = ConnectionState.DISCONNECTED
        self._permissions: dict[Permission, PermissionState] = {
            permission: PermissionState.NOT_REQUESTED for permission in Permission
        }
        self._auto_grant_permissions = auto_grant_permissions
        self._battery_percent = int(battery_percent)
        self._storage_free_mb = float(storage_free_mb)
        self._temperature_c = float(temperature_c)
        self._is_wearing = is_wearing
        self._battery_drain_per_capture = int(battery_drain_per_capture)

    @property
    def info(self) -> DeviceInfo:
        return self._info

    @property
    def connection_state(self) -> ConnectionState:
        return self._connection_state

    def connect(self) -> None:
        self._connection_state = ConnectionState.CONNECTED

    def disconnect(self) -> None:
        self._connection_state = ConnectionState.DISCONNECTED

    def status(self) -> DeviceStatus:
        return DeviceStatus(
            info=self._info,
            connection_state=self._connection_state,
            battery_percent=self._battery_percent,
            storage_free_mb=self._storage_free_mb,
            temperature_c=self._temperature_c,
            is_wearing=self._is_wearing,
            permissions=dict(self._permissions),
        )

    def request_permission(self, permission: Permission) -> PermissionState:
        if self._permissions[permission] == PermissionState.GRANTED:
            return PermissionState.GRANTED
        state = (
            PermissionState.GRANTED
            if self._auto_grant_permissions
            else PermissionState.DENIED
        )
        self._permissions[permission] = state
        return state

    def set_permission(
        self, permission: Permission, state: PermissionState
    ) -> None:
        self._permissions[permission] = state

    def update_status(
        self,
        *,
        battery_percent: int | None = None,
        storage_free_mb: float | None = None,
        temperature_c: float | None = None,
        is_wearing: bool | None = None,
    ) -> DeviceStatus:
        """Change simulated device state (for exploring low battery/thermal cases)."""
        if battery_percent is not None:
            if not 0 <= battery_percent <= 100:
                raise ValueError("battery_percent must be between 0 and 100")
            self._battery_percent = int(battery_percent)
        if storage_free_mb is not None:
            if storage_free_mb < 0:
                raise ValueError("storage_free_mb must not be negative")
            self._storage_free_mb = float(storage_free_mb)
        if temperature_c is not None:
            self._temperature_c = float(temperature_c)
        if is_wearing is not None:
            self._is_wearing = is_wearing
        return self.status()

    def capture_frame(self) -> Frame:
        if self._connection_state != ConnectionState.CONNECTED:
            raise DeviceNotConnectedError("The glasses are not connected.")
        if self._permissions[Permission.CAMERA] != PermissionState.GRANTED:
            raise PermissionDeniedError(
                "Camera permission has not been granted on the glasses."
            )
        if self._battery_percent <= 0:
            raise DeviceUnavailableError("The glasses battery is empty.")
        if self._storage_free_mb <= 0:
            raise DeviceUnavailableError("The glasses have no free storage.")

        capture = self._camera.capture()
        metadata = FrameMetadata(
            device_id=self._info.device_id,
            model=self._info.model,
            firmware_version=self._info.firmware_version,
            captured_at=capture.captured_at,
            width=capture.width,
            height=capture.height,
            format=capture.format,
            size_bytes=len(capture.image),
            battery_percent=self._battery_percent,
        )

        # Simulate the real-world cost of capturing a frame.
        self._battery_percent = max(
            0, self._battery_percent - self._battery_drain_per_capture
        )
        self._storage_free_mb = max(
            0.0, self._storage_free_mb - len(capture.image) / (1024 * 1024)
        )
        return Frame(image=capture.image, metadata=metadata)
