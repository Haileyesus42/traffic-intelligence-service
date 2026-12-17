"""Session orchestration for a wearable device."""

from __future__ import annotations

from types import TracebackType
from typing import Sequence

from .device import WearableDevice
from .transport import FrameTransport
from .errors import PermissionDeniedError
from .models import DeviceStatus, Permission, PermissionState, SessionResult


class GlassesSession:
    """connect -> permissions -> capture -> transmit -> disconnect."""

    def __init__(self, device: WearableDevice, transport: FrameTransport) -> None:
        self._device = device
        self._transport = transport

    def start(
        self,
        *,
        required_permissions: Sequence[Permission] = (Permission.CAMERA,),
    ) -> DeviceStatus:
        self._device.connect()
        for permission in required_permissions:
            state = self._device.request_permission(permission)
            if state != PermissionState.GRANTED:
                self._device.disconnect()
                raise PermissionDeniedError(
                    f"{permission.value} permission was not granted."
                )
        return self._device.status()

    def ask(
        self,
        question: str,
        *,
        context: str | None = None,
    ) -> SessionResult:
        frame = self._device.capture_frame()
        vision_result = self._transport.transmit(
            frame=frame,
            question=question,
            context=context,
        )
        return SessionResult(
            frame_metadata=frame.metadata,
            vision_result=vision_result,
            device_status=self._device.status(),
        )

    def close(self) -> None:
        self._device.disconnect()

    def __enter__(self) -> "GlassesSession":
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
