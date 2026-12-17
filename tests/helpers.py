"""Shared helpers for glasses-simulation tests."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO

from PIL import Image

from app.vision.models import ImageMetadata, VisionResult
from app.wearables.models import Frame, FrameMetadata

FIXED_TIME = datetime(2026, 12, 17, 9, 30, tzinfo=timezone.utc)


def png_bytes(size: tuple[int, int] = (40, 30)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, (30, 80, 160)).save(buffer, format="PNG")
    return buffer.getvalue()


def vision_result(
    answer: str = "A test answer.",
    *,
    context_used: str | None = None,
) -> VisionResult:
    return VisionResult(
        answer=answer,
        model="fake-vision-model",
        latency_ms=42,
        context_used=context_used,
        image=ImageMetadata(
            format="PNG",
            width=40,
            height=30,
            size_bytes=100,
        ),
    )


def frame(frame_bytes: bytes | None = None) -> Frame:
    return Frame(
        image=frame_bytes or png_bytes(),
        metadata=FrameMetadata(
            device_id="mock-glasses-001",
            model="Mock Ray-Ban Meta",
            firmware_version="1.0.0",
            captured_at=FIXED_TIME,
            width=40,
            height=30,
            format="PNG",
            size_bytes=len(frame_bytes or png_bytes()),
            battery_percent=84,
        ),
    )
