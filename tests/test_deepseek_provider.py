"""DeepSeek provider and provider-selection tests (no network calls)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import app.vision.providers.openai_compatible as compatible
from app.config import Settings
from app.vision.errors import ProviderNotConfiguredError
from app.vision.factory import build_engine
from app.vision.providers.deepseek_client import DeepSeekModelClient
from app.vision.providers.openai_client import OpenAIModelClient


class _FakeResponses:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(output_text="A red square.", model="deepseek-flash")


class _FakeOpenAI:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.responses = _FakeResponses()


def test_deepseek_client_uses_deepseek_base_url_and_key(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class StubOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(compatible, "OpenAI", StubOpenAI)

    DeepSeekModelClient(api_key="deepseek-key", timeout_seconds=12.5)

    assert captured == {
        "api_key": "deepseek-key",
        "base_url": "https://api.deepseek.com",
        "timeout": 12.5,
        "max_retries": 0,
    }


def test_deepseek_client_sends_the_v4_1_flash_vision_model() -> None:
    fake = _FakeOpenAI()
    provider = DeepSeekModelClient(api_key="deepseek-key", client=fake)

    answer = provider.analyze(
        image_data_url="data:image/png;base64,AAAA",
        question="What is this?",
    )

    assert answer.answer == "A red square."
    assert answer.model == "deepseek-flash"
    assert fake.responses.calls[0]["model"] == "deepseek-flash"


def test_missing_deepseek_key_names_the_correct_environment_variable() -> None:
    with pytest.raises(ProviderNotConfiguredError) as exc_info:
        DeepSeekModelClient(api_key=None).analyze(
            image_data_url="data:image/png;base64,AAAA",
            question="What is this?",
        )
    assert "DEEPSEEK_API_KEY" in str(exc_info.value)


def test_factory_defaults_to_deepseek(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class StubOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(compatible, "OpenAI", StubOpenAI)

    engine = build_engine(Settings(deepseek_api_key="deepseek-key"))

    assert engine.model == "deepseek-flash"
    assert captured["base_url"] == "https://api.deepseek.com"
    assert captured["api_key"] == "deepseek-key"


def test_factory_can_select_openai_as_an_alternative(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class StubOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(compatible, "OpenAI", StubOpenAI)

    engine = build_engine(
        Settings(
            vision_provider="openai",
            openai_api_key="openai-key",
            vision_model="gpt-test-model",
        )
    )

    assert engine.model == "gpt-test-model"
    assert captured["base_url"] == "https://api.openai.com/v1"
    assert captured["api_key"] == "openai-key"


def test_openai_client_is_still_a_distinct_provider() -> None:
    fake = _FakeOpenAI()
    provider = OpenAIModelClient(api_key="openai-key", model="gpt-test", client=fake)

    answer = provider.analyze(
        image_data_url="data:image/png;base64,AAAA",
        question="What is this?",
    )

    assert answer.answer == "A red square."


def test_web_search_tool_is_declared_when_enabled() -> None:
    fake = _FakeOpenAI()
    provider = DeepSeekModelClient(
        api_key="deepseek-key", client=fake, web_search=True
    )

    provider.analyze(
        image_data_url="data:image/png;base64,AAAA",
        question="What is this place?",
    )

    call = fake.responses.calls[0]
    assert call["tools"] == [{"type": "deepseek_web_search"}]
    assert "Web search is available" in call["instructions"]
    assert call["input"][0]["content"][1]["type"] == "input_image"


def test_web_search_tool_is_not_declared_by_default() -> None:
    fake = _FakeOpenAI()
    provider = DeepSeekModelClient(api_key="deepseek-key", client=fake)

    provider.analyze(
        image_data_url="data:image/png;base64,AAAA",
        question="What is this place?",
    )

    assert "tools" not in fake.responses.calls[0]
