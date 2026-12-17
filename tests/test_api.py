"""FastAPI endpoint tests using a fake provider (no paid API calls)."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.vision.engine import VisionEngine
from app.vision.errors import (
    ProviderAuthError,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.vision.image_processor import ImageProcessor
from app.vision.providers.base import ModelAnswer


def make_image(fmt: str = "PNG", size: tuple[int, int] = (24, 16)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, (30, 120, 200)).save(buffer, format=fmt)
    return buffer.getvalue()


class FakeLocationResolver:
    def __init__(self, hint: str | None = "Approximate location inferred from the request IP: Test City, Testland.") -> None:
        self.hint = hint
        self.calls: list[dict[str, Any]] = []

    def resolve_for_client(
        self,
        ip: str | None,
        *,
        allow_server_fallback: bool = False,
    ) -> str | None:
        self.calls.append(
            {"ip": ip, "allow_server_fallback": allow_server_fallback}
        )
        return self.hint


class FakeGrounding:
    def __init__(self, context: str = "Visual candidates: Blue Nile Falls") -> None:
        self.context = context
        self.calls: list[dict[str, Any]] = []

    def ground(self, *, image_bytes: bytes, media_type: str) -> str | None:
        self.calls.append({"image_bytes": image_bytes, "media_type": media_type})
        return self.context


class FakeProvider:
    model = "fake-vision-model"

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def analyze(
        self,
        *,
        image_data_url: str,
        question: str,
        context: str | None = None,
    ) -> ModelAnswer:
        self.calls.append(
            {
                "image_data_url": image_data_url,
                "question": question,
                "context": context,
            }
        )
        if self.error is not None:
            raise self.error
        return ModelAnswer(answer="There is a blue rectangle.", model=self.model)


def make_client(
    *,
    provider: FakeProvider | None = None,
    max_image_bytes: int = 10 * 1024 * 1024,
    configured: bool = True,
    location_resolver: Any | None = None,
    ip_location_enabled: bool = False,
    trust_proxy_headers: bool = False,
    visual_grounding: Any | None = None,
) -> tuple[TestClient, FakeProvider]:
    fake = provider or FakeProvider()
    settings = Settings(
        deepseek_api_key="test-key" if configured else None,
        vision_model="fake-vision-model",
        max_image_bytes=max_image_bytes,
        ip_location_enabled=ip_location_enabled,
        trust_proxy_headers=trust_proxy_headers,
    )
    engine = VisionEngine(
        provider=fake,
        visual_grounding=visual_grounding,
        image_processor=ImageProcessor(
            max_bytes=settings.max_image_bytes,
            max_dimension=settings.max_image_dimension,
            max_pixels=settings.max_image_pixels,
        ),
    )
    app = create_app(
        settings=settings,
        engine=engine,
        location_resolver=location_resolver,
    )
    return TestClient(app, raise_server_exceptions=False), fake


def test_health_reports_status_without_calling_provider() -> None:
    client, provider = make_client()

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["provider"] == "deepseek"
    assert body["model"] == "fake-vision-model"
    assert body["model_configured"] is True
    assert provider.calls == []


def test_health_reports_unconfigured_model() -> None:
    client, _ = make_client(configured=False)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_configured"] is False


def test_successful_analysis_returns_answer_and_image_metadata() -> None:
    client, provider = make_client()

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={"question": "What colour is it?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["answer"] == "There is a blue rectangle."
    assert body["model"] == "fake-vision-model"
    assert isinstance(body["latency_ms"], int) and body["latency_ms"] >= 0
    assert body["image"]["format"] == "PNG"
    assert (body["image"]["width"], body["image"]["height"]) == (24, 16)
    assert provider.calls[0]["question"] == "What colour is it?"
    assert provider.calls[0]["context"] is None


def test_missing_image_returns_400() -> None:
    client, _ = make_client()

    response = client.post(
        "/api/v1/vision/analyze",
        data={"question": "What is this?"},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_image"


def test_missing_question_returns_400() -> None:
    client, _ = make_client()

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_question"


def test_empty_question_returns_400() -> None:
    client, _ = make_client()

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={"question": "   "},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_question"


def test_invalid_image_content_returns_400() -> None:
    client, _ = make_client()

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", b"not an image", "image/png")},
        data={"question": "What is this?"},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_image"


def test_unsupported_format_returns_415() -> None:
    client, _ = make_client()

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.gif", make_image("GIF", (8, 8)), "image/gif")},
        data={"question": "What is this?"},
    )

    assert response.status_code == 415
    assert response.json()["code"] == "unsupported_image"


def test_oversized_upload_returns_413() -> None:
    client, _ = make_client(max_image_bytes=100)

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("big.png", b"x" * 200, "image/png")},
        data={"question": "What is this?"},
    )

    assert response.status_code == 413
    assert response.json()["code"] == "image_too_large"


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (ProviderTimeoutError("timed out"), 504, "provider_timeout"),
        (ProviderAuthError("bad credentials"), 502, "provider_auth_error"),
        (ProviderRateLimitError("rate limited"), 429, "provider_rate_limit"),
        (ProviderNotConfiguredError("not configured"), 503, "provider_not_configured"),
        (RuntimeError("boom with internal detail"), 500, "internal_error"),
    ],
)
def test_provider_and_unexpected_failures_are_mapped(
    error: Exception, status: int, code: str
) -> None:
    client, _ = make_client(provider=FakeProvider(error=error))

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={"question": "What is this?"},
    )

    assert response.status_code == status
    body = response.json()
    assert body["code"] == code
    assert "boom with internal detail" not in body["message"]
    assert "Traceback" not in body["message"]


def test_web_interface_is_served() -> None:
    client, _ = make_client()

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Umojee Vision Assistant" in response.text


def test_static_assets_are_served() -> None:
    client, _ = make_client()

    assert client.get("/style.css").status_code == 200
    assert client.get("/app.js").status_code == 200


def test_optional_context_is_forwarded_to_the_provider() -> None:
    client, provider = make_client()

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={
            "question": "What is this place?",
            "context": "Near Bahir Dar, Ethiopia",
        },
    )

    assert response.status_code == 200
    assert provider.calls[0]["context"] == "Near Bahir Dar, Ethiopia"


def test_overlong_context_returns_400() -> None:
    client, _ = make_client()

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={"question": "What is this?", "context": "x" * 1001},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_context"


def test_automatic_ip_location_is_used_when_no_context_is_sent() -> None:
    resolver = FakeLocationResolver("Approximate location inferred from the request IP: Bahir Dar, Ethiopia.")
    client, provider = make_client(
        location_resolver=resolver,
        ip_location_enabled=True,
        trust_proxy_headers=True,
    )

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={"question": "What is this place?"},
        headers={"X-Forwarded-For": "8.8.8.8, 10.0.0.1"},
    )

    assert response.status_code == 200
    assert resolver.calls == [
        {"ip": "8.8.8.8", "allow_server_fallback": True}
    ]
    assert provider.calls[0]["context"] == (
        "Approximate location inferred from the request IP: Bahir Dar, Ethiopia."
    )
    assert response.json()["context_used"].endswith("Bahir Dar, Ethiopia.")


def test_explicit_context_overrides_ip_location() -> None:
    resolver = FakeLocationResolver()
    client, provider = make_client(
        location_resolver=resolver,
        ip_location_enabled=True,
        trust_proxy_headers=True,
    )

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={
            "question": "What is this place?",
            "context": "Precise GPS location from the phone app",
        },
        headers={"X-Forwarded-For": "8.8.8.8"},
    )

    assert response.status_code == 200
    assert resolver.calls == []
    assert provider.calls[0]["context"] == "Precise GPS location from the phone app"


def test_location_lookup_failure_does_not_fail_the_analysis() -> None:
    resolver = FakeLocationResolver(hint=None)
    client, provider = make_client(
        location_resolver=resolver,
        ip_location_enabled=True,
        trust_proxy_headers=True,
    )

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={"question": "What is this place?"},
        headers={"X-Forwarded-For": "8.8.8.8"},
    )

    assert response.status_code == 200
    assert provider.calls[0]["context"] is None
    assert response.json()["context_used"] is None


def test_forwarded_header_is_ignored_unless_proxy_headers_are_trusted() -> None:
    resolver = FakeLocationResolver()
    client, _ = make_client(
        location_resolver=resolver,
        ip_location_enabled=True,
        trust_proxy_headers=False,
    )

    client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={"question": "What is this place?"},
        headers={"X-Forwarded-For": "8.8.8.8"},
    )

    assert resolver.calls[0]["ip"] != "8.8.8.8"


def test_visual_grounding_context_is_included_in_the_response() -> None:
    grounding = FakeGrounding()
    client, provider = make_client(visual_grounding=grounding)

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={"question": "What is this place?"},
    )

    assert response.status_code == 200
    assert "Blue Nile Falls" in provider.calls[0]["context"]
    assert "Blue Nile Falls" in response.json()["context_used"]
    assert grounding.calls[0]["media_type"] == "image/png"


def test_device_metadata_is_appended_to_the_context() -> None:
    client, provider = make_client()

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={
            "question": "What is this place?",
            "device_metadata": "Wearable capture metadata: device_id=mock-glasses-001; battery=84%",
        },
    )

    assert response.status_code == 200
    assert provider.calls[0]["context"] == (
        "Wearable capture metadata: device_id=mock-glasses-001; battery=84%"
    )
    assert "mock-glasses-001" in response.json()["context_used"]


def test_device_metadata_fits_alongside_location_context() -> None:
    resolver = FakeLocationResolver()
    client, provider = make_client(
        location_resolver=resolver,
        ip_location_enabled=True,
        trust_proxy_headers=True,
    )

    response = client.post(
        "/api/v1/vision/analyze",
        files={"image": ("photo.png", make_image(), "image/png")},
        data={
            "question": "What is this place?",
            "device_metadata": "Wearable capture metadata: device_id=mock-glasses-001",
        },
        headers={"X-Forwarded-For": "8.8.8.8"},
    )

    assert response.status_code == 200
    context = provider.calls[0]["context"]
    assert "Test City" in context
    assert "device_id=mock-glasses-001" in context
