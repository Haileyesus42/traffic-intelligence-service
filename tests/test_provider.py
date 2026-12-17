"""Tests for the OpenAI Responses API provider adapter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAIError,
    RateLimitError,
)

from app.vision.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.vision.providers.openai_client import OpenAIModelClient

IMAGE_DATA_URL = "data:image/png;base64,AAAA"
QUESTION = "What is in this image?"


def _http_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.com/v1/responses")


def _http_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code, request=_http_request())


class FakeResponses:
    def __init__(self, *, response: Any = None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._response = response
        self._error = error

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


class FakeOpenAI:
    def __init__(self, *, response: Any = None, error: Exception | None = None) -> None:
        self.responses = FakeResponses(response=response, error=error)


def _client(**kwargs: Any) -> OpenAIModelClient:
    return OpenAIModelClient(
        api_key="sk-test-key",
        model="gpt-6.3-astra",
        detail="low",
        client=FakeOpenAI(**kwargs),
    )


def test_successful_response_is_returned_with_model_and_request_shape() -> None:
    fake = FakeOpenAI(
        response=SimpleNamespace(output_text="  A red cube.  ", model="gpt-6.3-astra")
    )
    provider = OpenAIModelClient(
        api_key="sk-test-key",
        model="gpt-6.3-astra",
        detail="low",
        client=fake,
    )

    answer = provider.analyze(image_data_url=IMAGE_DATA_URL, question=QUESTION)

    assert answer.answer == "A red cube."
    assert answer.model == "gpt-6.3-astra"
    assert len(fake.responses.calls) == 1
    call = fake.responses.calls[0]
    assert call["model"] == "gpt-6.3-astra"
    content = call["input"][0]["content"]
    assert content[0] == {"type": "input_text", "text": QUESTION}
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"] == IMAGE_DATA_URL
    assert content[1]["detail"] == "low"
    assert "Never invent" in call["instructions"]
    assert "not necessarily where the photo was taken" in call["instructions"]


def test_missing_api_key_fails_clearly_without_calling_network() -> None:
    provider = OpenAIModelClient(api_key=None, model="gpt-6.3-astra")

    with pytest.raises(ProviderNotConfiguredError):
        provider.analyze(image_data_url=IMAGE_DATA_URL, question=QUESTION)


def test_empty_answer_is_reported_as_bad_response() -> None:
    with pytest.raises(ProviderResponseError):
        _client(response=SimpleNamespace(output_text="   ", model="m")).analyze(
            image_data_url=IMAGE_DATA_URL, question=QUESTION
        )


def test_timeout_maps_to_provider_timeout() -> None:
    error = APITimeoutError(request=_http_request())
    with pytest.raises(ProviderTimeoutError):
        _client(error=error).analyze(image_data_url=IMAGE_DATA_URL, question=QUESTION)


def test_authentication_error_maps_to_provider_auth_error() -> None:
    error = AuthenticationError(
        "invalid key sk-secret-should-not-leak",
        response=_http_response(401),
        body=None,
    )
    with pytest.raises(ProviderAuthError) as exc_info:
        _client(error=error).analyze(image_data_url=IMAGE_DATA_URL, question=QUESTION)
    assert "sk-secret-should-not-leak" not in str(exc_info.value)


def test_rate_limit_maps_to_provider_rate_limit() -> None:
    error = RateLimitError(
        "too many requests", response=_http_response(429), body=None
    )
    with pytest.raises(ProviderRateLimitError):
        _client(error=error).analyze(image_data_url=IMAGE_DATA_URL, question=QUESTION)


def test_connection_error_maps_to_provider_unavailable() -> None:
    error = APIConnectionError(request=_http_request())
    with pytest.raises(ProviderUnavailableError):
        _client(error=error).analyze(image_data_url=IMAGE_DATA_URL, question=QUESTION)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, ProviderAuthError),
        (403, ProviderAuthError),
        (429, ProviderRateLimitError),
        (500, ProviderUnavailableError),
        (503, ProviderUnavailableError),
        (400, ProviderError),
    ],
)
def test_http_status_errors_are_mapped(status: int, expected: type[Exception]) -> None:
    error = APIStatusError(
        "provider failure", response=_http_response(status), body=None
    )
    with pytest.raises(expected):
        _client(error=error).analyze(image_data_url=IMAGE_DATA_URL, question=QUESTION)


def test_unknown_openai_error_is_mapped_to_provider_error() -> None:
    with pytest.raises(ProviderError):
        _client(error=OpenAIError("unexpected")).analyze(
            image_data_url=IMAGE_DATA_URL, question=QUESTION
        )


def test_context_and_grounding_instructions_are_sent() -> None:
    fake = FakeOpenAI(
        response=SimpleNamespace(output_text="Blue Nile Falls.", model="gpt-6.3-astra")
    )
    provider = OpenAIModelClient(
        api_key="sk-test-key",
        model="gpt-6.3-astra",
        client=fake,
    )

    provider.analyze(
        image_data_url=IMAGE_DATA_URL,
        question="What is this place?",
        context="Near Bahir Dar, Ethiopia",
    )

    call = fake.responses.calls[0]
    assert "Never invent" in call["instructions"]
    assert "not necessarily where the photo was taken" in call["instructions"]
    text = call["input"][0]["content"][0]["text"]
    assert text.startswith("What is this place?")
    assert "Additional context from the user:" in text
    assert "Near Bahir Dar, Ethiopia" in text
