"""VisionEngine: the interface-independent orchestration layer.

The engine accepts image bytes and a question, validates both, preprocesses
the image, asks the configured provider, and returns a structured result with
latency. It has no dependency on FastAPI, the CLI, or any particular provider.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

from .errors import InvalidContextError, InvalidQuestionError
from .image_processor import ImageProcessor
from .models import ImageMetadata, VisionResult
from .grounding.base import VisualGroundingProvider
from .providers.base import ModelClient

logger = logging.getLogger(__name__)

MAX_QUESTION_LENGTH = 2000
MAX_CONTEXT_LENGTH = 1000
MAX_PROVIDER_CONTEXT_CHARS = 2000


class VisionEngine:
    """Analyze an image with a natural-language question."""

    def __init__(
        self,
        *,
        provider: ModelClient,
        image_processor: ImageProcessor,
        visual_grounding: VisualGroundingProvider | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._provider = provider
        self._image_processor = image_processor
        self._visual_grounding = visual_grounding
        self._clock = clock

    @property
    def model(self) -> str:
        return self._provider.model

    def analyze(
        self,
        image: bytes,
        question: str,
        context: str | None = None,
    ) -> VisionResult:
        """Validate, preprocess, analyze and return a structured result.

        ``context`` is optional user-supplied grounding such as a location or
        event description. Provider errors (timeout, auth, rate limit, etc.)
        are allowed to propagate as domain errors in :mod:`app.vision.errors`.
        """
        normalized_question = self._validate_question(question)
        normalized_context = self._validate_context(context)
        started = self._clock()

        processed = self._image_processor.process(image)

        visual_context: str | None = None
        if self._visual_grounding is not None:
            try:
                visual_context = self._visual_grounding.ground(
                    image_bytes=processed.data,
                    media_type=processed.media_type,
                )
            except Exception:  # noqa: BLE001 - optional provider must never break analysis
                logger.warning(
                    "Visual grounding failed; continuing without it", exc_info=True
                )
            if visual_context:
                logger.info("Visual grounding context was added")

        combined_context = self._compose_context(normalized_context, visual_context)
        answer = self._provider.analyze(
            image_data_url=processed.to_data_url(),
            question=normalized_question,
            context=combined_context,
        )

        elapsed_ms = max(0, int(round((self._clock() - started) * 1000)))
        logger.info(
            "Vision analysis complete model=%s latency_ms=%s image_bytes=%s",
            answer.model,
            elapsed_ms,
            len(processed.data),
        )
        return VisionResult(
            answer=answer.answer,
            model=answer.model,
            latency_ms=elapsed_ms,
            context_used=combined_context,
            image=ImageMetadata(
                format=processed.format,
                width=processed.width,
                height=processed.height,
                size_bytes=len(processed.data),
                original_format=processed.original_format,
                original_width=processed.original_width,
                original_height=processed.original_height,
                original_size_bytes=processed.original_size_bytes,
                resized=processed.resized,
                orientation_corrected=processed.orientation_corrected,
            ),
        )

    @staticmethod
    def _validate_question(question: str) -> str:
        if not isinstance(question, str):
            raise InvalidQuestionError("The question must be text.")
        normalized = question.strip()
        if not normalized:
            raise InvalidQuestionError("Please provide a question about the image.")
        if len(normalized) > MAX_QUESTION_LENGTH:
            raise InvalidQuestionError(
                f"The question must be at most {MAX_QUESTION_LENGTH} characters."
            )
        return normalized

    @staticmethod
    def _validate_context(context: str | None) -> str | None:
        if context is None:
            return None
        if not isinstance(context, str):
            raise InvalidContextError("The context must be text.")
        normalized = context.strip()
        if not normalized:
            return None
        if len(normalized) > MAX_CONTEXT_LENGTH:
            raise InvalidContextError(
                f"Context must be at most {MAX_CONTEXT_LENGTH} characters."
            )
        return normalized

    @staticmethod
    def _compose_context(base: str | None, grounding: str | None) -> str | None:
        parts = [part for part in (base, grounding) if part]
        if not parts:
            return None
        return "\n\n".join(parts)[:MAX_PROVIDER_CONTEXT_CHARS]
