"""Tests for the interface-independent VisionEngine."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import pytest
from PIL import Image

from app.vision.engine import MAX_CONTEXT_LENGTH, MAX_QUESTION_LENGTH, VisionEngine
from app.vision.errors import (
    InvalidContextError,
    InvalidImageError,
    InvalidQuestionError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.vision.image_processor import ImageProcessor
from app.vision.providers.base import ModelAnswer


def make_png(size: tuple[int, int] = (20, 10)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeProvider:
    model = "fake-vision-model"

    def __init__(self, *, answer: str = "A cat.", error: Exception | None = None) -> None:
        self._answer = answer
        self._error = error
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
        if self._error is not None:
            raise self._error
        return ModelAnswer(answer=self._answer, model=self.model)


def make_engine(provider: FakeProvider, **kwargs: Any) -> VisionEngine:
    processor = ImageProcessor(
        max_bytes=kwargs.pop("max_bytes", 5 * 1024 * 1024),
        max_dimension=kwargs.pop("max_dimension", 2048),
        max_pixels=kwargs.pop("max_pixels", 40_000_000),
    )
    return VisionEngine(provider=provider, image_processor=processor, **kwargs)


def test_successful_analysis_returns_structured_result() -> None:
    provider = FakeProvider(answer="  A red square.  ")
    ticks = iter([100.0, 100.25])
    engine = make_engine(provider, clock=lambda: next(ticks))

    result = engine.analyze(make_png((40, 20)), "  What colour is this?  ")

    assert result.status == "success"
    assert result.answer == "  A red square.  "
    assert result.model == "fake-vision-model"
    assert result.latency_ms == 250
    assert result.image.format == "PNG"
    assert (result.image.width, result.image.height) == (40, 20)
    assert result.image.original_width == 40
    assert provider.calls[0]["question"] == "What colour is this?"
    assert provider.calls[0]["context"] is None
    assert result.context_used is None
    assert provider.calls[0]["image_data_url"].startswith("data:image/png;base64,")


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_empty_question_is_rejected_before_processing(question: str) -> None:
    provider = FakeProvider()
    engine = make_engine(provider)

    with pytest.raises(InvalidQuestionError):
        engine.analyze(make_png(), question)

    assert provider.calls == []


def test_non_string_question_is_rejected() -> None:
    provider = FakeProvider()
    engine = make_engine(provider)

    with pytest.raises(InvalidQuestionError):
        engine.analyze(make_png(), None)  # type: ignore[arg-type]


def test_overlong_question_is_rejected() -> None:
    provider = FakeProvider()
    engine = make_engine(provider)

    with pytest.raises(InvalidQuestionError):
        engine.analyze(make_png(), "x" * (MAX_QUESTION_LENGTH + 1))

    assert provider.calls == []


def test_invalid_image_is_rejected_before_provider_call() -> None:
    provider = FakeProvider()
    engine = make_engine(provider)

    with pytest.raises(InvalidImageError):
        engine.analyze(b"not an image", "What is this?")

    assert provider.calls == []


@pytest.mark.parametrize(
    "error",
    [
        ProviderTimeoutError("timed out"),
        ProviderAuthError("bad credentials"),
        ProviderRateLimitError("rate limited"),
        ProviderUnavailableError("unreachable"),
        ProviderError("provider failed"),
    ],
)
def test_provider_errors_propagate(error: Exception) -> None:
    provider = FakeProvider(error=error)
    engine = make_engine(provider)

    with pytest.raises(type(error)):
        engine.analyze(make_png(), "What is this?")


def test_latency_covers_image_processing_and_provider_call() -> None:
    provider = FakeProvider()
    ticks = iter([5.0, 6.5])
    engine = make_engine(provider, clock=lambda: next(ticks))

    result = engine.analyze(make_png(), "Describe it.")

    assert result.latency_ms == 1500


def test_context_is_normalized_and_passed_to_provider() -> None:
    provider = FakeProvider()
    engine = make_engine(provider)

    result = engine.analyze(
        make_png(),
        "What is this place?",
        context="  Near Bahir Dar, Ethiopia  ",
    )

    assert provider.calls[0]["context"] == "Near Bahir Dar, Ethiopia"
    assert result.context_used == "Near Bahir Dar, Ethiopia"


def test_blank_context_is_treated_as_none() -> None:
    provider = FakeProvider()
    engine = make_engine(provider)

    engine.analyze(make_png(), "What is this?", context="   ")

    assert provider.calls[0]["context"] is None


def test_overlong_context_is_rejected() -> None:
    provider = FakeProvider()
    engine = make_engine(provider)

    with pytest.raises(InvalidContextError):
        engine.analyze(
            make_png(),
            "What is this?",
            context="x" * (MAX_CONTEXT_LENGTH + 1),
        )

    assert provider.calls == []


class FakeGrounding:
    def __init__(
        self,
        *,
        context: str | None = "Visual search candidates from Google Cloud Vision (hints, not proof): Landmark candidates: Blue Nile Falls",
        error: Exception | None = None,
    ) -> None:
        self.context = context
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def ground(self, *, image_bytes: bytes, media_type: str) -> str | None:
        self.calls.append({"image_bytes": image_bytes, "media_type": media_type})
        if self.error is not None:
            raise self.error
        return self.context


def test_visual_grounding_is_combined_with_the_base_context() -> None:
    provider = FakeProvider()
    grounding = FakeGrounding()
    engine = make_engine(provider, visual_grounding=grounding)

    result = engine.analyze(
        make_png(),
        "What is this place?",
        context="Location: Addis Ababa, Ethiopia",
    )

    combined = provider.calls[0]["context"]
    assert "Location: Addis Ababa, Ethiopia" in combined
    assert "Blue Nile Falls" in combined
    assert result.context_used == combined
    assert grounding.calls[0]["media_type"] == "image/png"


def test_visual_grounding_can_supply_context_without_a_base_context() -> None:
    provider = FakeProvider()
    grounding = FakeGrounding(context="Visual candidates: Eiffel Tower")
    engine = make_engine(provider, visual_grounding=grounding)

    result = engine.analyze(make_png(), "What is this?")

    assert provider.calls[0]["context"] == "Visual candidates: Eiffel Tower"
    assert result.context_used == "Visual candidates: Eiffel Tower"


def test_visual_grounding_failure_does_not_break_analysis() -> None:
    provider = FakeProvider()
    grounding = FakeGrounding(error=RuntimeError("google is down"))
    engine = make_engine(provider, visual_grounding=grounding)

    result = engine.analyze(
        make_png(), "What is this place?", context="Location: Ethiopia"
    )

    assert result.answer
    assert result.context_used == "Location: Ethiopia"
    assert provider.calls[0]["context"] == "Location: Ethiopia"
