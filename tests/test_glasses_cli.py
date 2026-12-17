"""Tests for the mock glasses simulator CLI."""

from __future__ import annotations

from pathlib import Path

from app.cli.glasses import main
from app.wearables.camera import MockCamera
from app.wearables.mock_device import MockGlassesDevice
from tests.helpers import png_bytes, vision_result


class FakeTransport:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def transmit(self, *, frame, question, context=None):
        self.calls.append(
            {"frame": frame, "question": question, "context": context}
        )
        return vision_result(answer="A simulated answer.")


def make_device(*, auto_grant: bool = True) -> MockGlassesDevice:
    return MockGlassesDevice(
        camera=MockCamera(images=[png_bytes()]),
        auto_grant_permissions=auto_grant,
    )


def test_cli_runs_a_full_simulated_session(capsys) -> None:
    transport = FakeTransport()

    exit_code = main(
        ["--question", "What is this place?"],
        device=make_device(),
        transport=transport,
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Connected: mock-glasses-001" in captured.out
    assert "Camera permission: granted" in captured.out
    assert "Captured: PNG 40x30" in captured.out
    assert "A simulated answer." in captured.out
    assert "Device disconnected." in captured.out
    assert transport.calls[0]["question"] == "What is this place?"


def test_cli_reports_permission_denial(capsys) -> None:
    exit_code = main(
        ["--question", "What is this?"],
        device=make_device(auto_grant=False),
        transport=FakeTransport(),
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "permission was not granted" in captured.err


def test_deny_camera_flag_simulates_denial(capsys) -> None:
    exit_code = main(["--deny-camera"], transport=FakeTransport())

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "camera permission was not granted" in captured.err


def test_cli_missing_image_returns_path_error(tmp_path: Path, capsys) -> None:
    exit_code = main(
        ["--image", str(tmp_path / "nope.png")],
        transport=FakeTransport(),
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Error:" in captured.err
