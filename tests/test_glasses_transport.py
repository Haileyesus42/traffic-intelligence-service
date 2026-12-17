"""Tests for in-memory and HTTP frame transports."""

from __future__ import annotations

import httpx
import pytest

from app.wearables.errors import FrameTransmissionError
from app.wearables.transport import HttpVisionTransport, InMemoryVisionTransport
from tests.helpers import frame, vision_result


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def analyze(self, image: bytes, question: str, context: str | None = None):
        self.calls.append(
            {"image": image, "question": question, "context": context}
        )
        return vision_result(context_used=context)


def test_in_memory_transport_sends_image_question_and_metadata() -> None:
    engine = FakeEngine()
    transport = InMemoryVisionTransport(engine)
    captured = frame()

    result = transport.transmit(
        frame=captured,
        question="What is this place?",
        context="Location: Addis Ababa, Ethiopia",
    )

    assert result.answer == "A test answer."
    call = engine.calls[0]
    assert call["image"] == captured.image
    assert call["question"] == "What is this place?"
    assert "Location: Addis Ababa, Ethiopia" in call["context"]
    assert "device_id=mock-glasses-001" in call["context"]
    assert "resolution=40x30" in call["context"]


def test_http_transport_posts_image_question_context_and_metadata() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["content"] = request.content
        seen["content_type"] = request.headers.get("content-type", "")
        return httpx.Response(200, json=vision_result().model_dump(mode="json"))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    transport = HttpVisionTransport(
        "https://example.test/api/v1/vision/analyze", client=client
    )

    result = transport.transmit(
        frame=frame(),
        question="What is this place?",
        context="Explicit context",
    )

    assert result.answer == "A test answer."
    body = seen["content"]
    assert isinstance(body, bytes)
    assert seen["content_type"].startswith("multipart/form-data; boundary=")
    assert b'name="question"' in body
    assert b"What is this place?" in body
    assert b'name="context"' in body
    assert b"Explicit context" in body
    assert b'name="device_metadata"' in body
    assert b"device_id=mock-glasses-001" in body
    assert b'name="image"' in body


def test_http_transport_surfaces_api_error_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, json={"status": "error", "message": "The image is invalid."}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    transport = HttpVisionTransport("https://example.test/analyze", client=client)

    with pytest.raises(FrameTransmissionError, match="The image is invalid."):
        transport.transmit(frame=frame(), question="What is this?")


def test_http_transport_surfaces_unreachable_service() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    transport = HttpVisionTransport("https://example.test/analyze", client=client)

    with pytest.raises(FrameTransmissionError, match="Could not reach"):
        transport.transmit(frame=frame(), question="What is this?")


def test_http_transport_rejects_invalid_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    transport = HttpVisionTransport("https://example.test/analyze", client=client)

    with pytest.raises(FrameTransmissionError, match="invalid response"):
        transport.transmit(frame=frame(), question="What is this?")
