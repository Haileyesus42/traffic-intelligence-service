"""Frame transports: connect the simulated glasses to the vision service."""

from __future__ import annotations

from typing import Protocol

import httpx
from pydantic import ValidationError

from app.vision.engine import VisionEngine
from app.vision.models import VisionResult

from .errors import FrameTransmissionError
from .models import Frame

_EXTENSION_BY_FORMAT = {
    "JPEG": "jpg",
    "JPG": "jpg",
    "PNG": "png",
    "WEBP": "webp",
}


class FrameTransport(Protocol):
    def transmit(
        self,
        *,
        frame: Frame,
        question: str,
        context: str | None = None,
    ) -> VisionResult:
        ...


class InMemoryVisionTransport:
    """Send the frame directly to a VisionEngine (no network)."""

    def __init__(self, engine: VisionEngine) -> None:
        self._engine = engine

    def transmit(
        self,
        *,
        frame: Frame,
        question: str,
        context: str | None = None,
    ) -> VisionResult:
        metadata_context = frame.metadata.to_context_text()
        combined = "\n\n".join(
            part for part in (context, metadata_context) if part
        )
        return self._engine.analyze(frame.image, question, context=combined)


class HttpVisionTransport:
    """POST the frame and its metadata to the existing vision API."""

    def __init__(
        self,
        endpoint: str,
        *,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._timeout_seconds = timeout_seconds
        self._client = client

    def transmit(
        self,
        *,
        frame: Frame,
        question: str,
        context: str | None = None,
    ) -> VisionResult:
        extension = _EXTENSION_BY_FORMAT.get(frame.metadata.format.upper(), "jpg")
        filename = f"glasses-frame.{extension}"
        data = {
            "question": question,
            "device_metadata": frame.metadata.to_context_text(),
        }
        if context:
            data["context"] = context
        files = {
            "image": (filename, frame.image, frame.metadata.media_type),
        }

        try:
            if self._client is not None:
                response = self._client.post(
                    self._endpoint,
                    data=data,
                    files=files,
                    timeout=self._timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self._timeout_seconds) as client:
                    response = client.post(self._endpoint, data=data, files=files)
        except httpx.HTTPError as exc:
            raise FrameTransmissionError(
                "Could not reach the vision service."
            ) from exc

        if response.status_code >= 400:
            message = f"Vision service returned HTTP {response.status_code}."
            try:
                payload = response.json()
                if isinstance(payload, dict) and isinstance(payload.get("message"), str):
                    message = payload["message"]
            except ValueError:
                pass
            raise FrameTransmissionError(message)

        try:
            payload = response.json()
        except ValueError as exc:
            raise FrameTransmissionError(
                "Vision service returned an invalid response."
            ) from exc
        try:
            return VisionResult.model_validate(payload)
        except ValidationError as exc:
            raise FrameTransmissionError(
                "Vision service returned an unexpected response."
            ) from exc
