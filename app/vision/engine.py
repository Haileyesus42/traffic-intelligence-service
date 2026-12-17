"""VisionEngine: the interface-independent orchestration layer.

The engine accepts image bytes and a question, validates both, preprocesses
the image, asks the configured provider, and returns a structured result with
latency. It has no dependency on FastAPI, the CLI, or any particular provider.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

from .errors import InvalidQuestionError
from .image_processor import ImageProcessor
from .models import ImageMetadata, VisionResult
from .providers.base import ModelClient

logger = logging.getLogger(__name__)

MAX_QUESTION_LENGTH = 2000


class VisionEngine:
    """Analyze an image with a natural-language question."""

    def __init__(
        self,
        *,
        provider: ModelClient,
        image_processor: ImageProcessor,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._provider = provider
        self._image_processor = image_processor
        self._clock = clock

    @property
    def model(self) -> str:
        return self._provider.model

    def analyze(self, image: bytes, question: str) -> VisionResult:
        """Validate, preprocess, analyze and return a structured result.

        Provider errors (timeout, auth, rate limit, etc.) are allowed to
        propagate as domain errors in :mod:`app.vision.errors`.
        """
        normalized_question = self._validate_question(question)
        started = self._clock()

        processed = self._image_processor.process(image)
        answer = self._provider.analyze(
            image_data_url=processed.to_data_url(),
            question=normalized_question,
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
