"""Tests for the glasses session orchestration."""

from __future__ import annotations

import pytest

from app.wearables.camera import MockCamera
from app.wearables.errors import DeviceNotConnectedError, PermissionDeniedError
from app.wearables.mock_device import MockGlassesDevice
from app.wearables.models import ConnectionState
from app.wearables.session import GlassesSession
from tests.helpers import png_bytes, vision_result


class FakeTransport:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transmit(self, *, frame, question, context=None):
        self.calls.append(
            {"frame": frame, "question": question, "context": context}
        )
        return vision_result(context_used=context)


def make_device(**kwargs) -> MockGlassesDevice:
    return MockGlassesDevice(
        camera=MockCamera(images=[png_bytes()]),
        **kwargs,
    )


def test_session_connects_captures_transmits_and_disconnects() -> None:
    device = make_device()
    transport = FakeTransport()
    session = GlassesSession(device, transport)

    with session:
        result = session.ask("What is this place?", context="Location: Ethiopia")

    assert device.connection_state == ConnectionState.DISCONNECTED
    assert result.frame_metadata.device_id == "mock-glasses-001"
    assert result.vision_result.answer == "A test answer."
    assert transport.calls[0]["question"] == "What is this place?"
    assert transport.calls[0]["context"] == "Location: Ethiopia"
    assert result.device_status.battery_percent == 84


def test_permission_denial_disconnects_the_device() -> None:
    device = make_device(auto_grant_permissions=False)
    session = GlassesSession(device, FakeTransport())

    with pytest.raises(PermissionDeniedError):
        session.start()

    assert device.connection_state == ConnectionState.DISCONNECTED


def test_ask_before_start_fails() -> None:
    device = make_device()
    session = GlassesSession(device, FakeTransport())

    with pytest.raises(DeviceNotConnectedError):
        session.ask("What is this?")
