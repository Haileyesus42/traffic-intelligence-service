"""Mock camera: produces valid image frames without hardware."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image, ImageDraw

from .errors import CameraCaptureError
from .models import CameraCapture


class MockCamera:
    """A camera that cycles through supplied images or a synthetic test frame."""

    def __init__(
        self,
        *,
        images: Sequence[bytes] | None = None,
        image_paths: Sequence[str | Path] | None = None,
        synthetic_size: tuple[int, int] = (640, 480),
        capture_delay_seconds: float = 0.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if images is not None and image_paths is not None:
            raise ValueError("Provide either images or image_paths, not both")
        if image_paths is not None:
            try:
                frames = [Path(path).read_bytes() for path in image_paths]
            except OSError as exc:
                raise ValueError(f"Could not read mock camera image: {exc}") from exc
        elif images is not None:
            frames = list(images)
        else:
            frames = [self._synthetic_frame(synthetic_size)]
        if not frames:
            raise ValueError("MockCamera needs at least one image")
        self._frames = frames
        self._index = 0
        self._capture_delay_seconds = capture_delay_seconds
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.fail_capture = False

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    def capture(self) -> CameraCapture:
        if self.fail_capture:
            raise CameraCaptureError("The mock camera is unavailable.")
        if self._capture_delay_seconds > 0:
            time.sleep(self._capture_delay_seconds)
        image = self._frames[self._index % len(self._frames)]
        self._index += 1
        try:
            with Image.open(BytesIO(image)) as decoded:
                width, height = decoded.size
                image_format = (decoded.format or "UNKNOWN").upper()
        except (OSError, ValueError) as exc:
            raise CameraCaptureError("The mock camera produced an invalid image.") from exc
        return CameraCapture(
            image=image,
            width=width,
            height=height,
            format=image_format,
            captured_at=self._clock(),
        )

    @staticmethod
    def _synthetic_frame(size: tuple[int, int]) -> bytes:
        width, height = size
        image = Image.new("RGB", size, (60, 110, 160))
        draw = ImageDraw.Draw(image)
        for y in range(height):
            fraction = y / max(1, height - 1)
            draw.line(
                (0, y, width, y),
                fill=(
                    int(40 + 90 * fraction),
                    int(90 + 110 * fraction),
                    int(170 - 40 * fraction),
                ),
            )
        draw.ellipse(
            (width * 0.70, height * 0.12, width * 0.90, height * 0.32),
            fill=(250, 220, 130),
        )
        draw.polygon(
            [
                (0, height),
                (width * 0.18, height * 0.62),
                (width * 0.42, height * 0.78),
                (width * 0.65, height * 0.50),
                (width, height * 0.72),
                (width, height),
            ],
            fill=(38, 105, 72),
        )
        draw.rectangle(
            (width * 0.42, height * 0.80, width * 0.58, height * 0.92),
            fill=(225, 210, 180),
        )
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=88)
        return buffer.getvalue()
