"""Errors for the wearable/glasses simulation layer."""

from __future__ import annotations


class WearableError(Exception):
    """Base class for expected wearable simulation failures."""


class DeviceNotConnectedError(WearableError):
    pass


class PermissionDeniedError(WearableError):
    pass


class CameraCaptureError(WearableError):
    pass


class FrameTransmissionError(WearableError):
    pass


class DeviceUnavailableError(WearableError):
    pass
