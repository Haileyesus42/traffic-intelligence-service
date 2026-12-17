"""Tests for the mock camera."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO

import pytest
from PIL import Image

from app.wearables.camera import MockCamera
from app.wearables.errors import CameraCaptureError

FIXED_TIME = datetime(2026, 12, 17, 9, 30, tzinfo=timezone.utc)


def png_bytes(size: tuple[int, int] = (32, 24)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, (20, 140, 90)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_synthetic_frame_is_valid_and_carries_metadata() -> None:
    camera = MockCamera(clock=lambda: FIXED_TIME)

    capture = camera.capture()

    assert capture.format == "JPEG"
    assert (capture.width, capture.height) == (640, 480)
    assert capture.captured_at == FIXED_TIME
    with Image.open(BytesIO(capture.image)) as decoded:
        assert decoded.size == (640, 480)


def test_image_files_are_read_and_cycled(tmp_path) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(png_bytes((32, 24)))
    second.write_bytes(png_bytes((48, 16)))
    camera = MockCamera(image_paths=[first, second], clock=lambda: FIXED_TIME)

    assert camera.frame_count == 2
    capture1 = camera.capture()
    capture2 = camera.capture()
    capture3 = camera.capture()

    assert (capture1.width, capture1.height) == (32, 24)
    assert (capture2.width, capture2.height) == (48, 16)
    assert (capture3.width, capture3.height) == (32, 24)
    assert capture1.format == "PNG"


def test_missing_image_path_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError):
        MockCamera(image_paths=[tmp_path / "missing.png"])


def test_both_images_and_paths_are_rejected(tmp_path) -> None:
    with pytest.raises(ValueError):
        MockCamera(images=[png_bytes()], image_paths=[tmp_path / "a.png"])


def test_empty_image_sequence_is_rejected() -> None:
    with pytest.raises(ValueError):
        MockCamera(images=[])


def test_invalid_image_bytes_raise_capture_error() -> None:
    camera = MockCamera(images=[b"not an image"])

    with pytest.raises(CameraCaptureError):
        camera.capture()


def test_simulated_camera_failure_is_reported() -> None:
    camera = MockCamera(clock=lambda: FIXED_TIME)
    camera.fail_capture = True

    with pytest.raises(CameraCaptureError):
        camera.capture()
