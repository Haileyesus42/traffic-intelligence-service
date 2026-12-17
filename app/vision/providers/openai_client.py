"""OpenAI Responses API implementation of the vision model client."""

from __future__ import annotations

import logging
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    PermissionDeniedError,
    RateLimitError,
)

from ..errors import (
    ProviderAuthError,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    ProviderError,
)
from .base import ModelAnswer

logger = logging.getLogger(__name__)


class OpenAIModelClient:
    """Call the OpenAI Responses API with a base64 image and a question.

    The model and detail level are supplied by configuration. This client
    never falls back to a different model or provider.
    """

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        detail: str = "auto",
        timeout_seconds: float = 60.0,
        client: Any | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("A model identifier is required")
        self._model = model
        self._detail = detail
        self._api_key = (api_key or "").strip() or None
        # When no key is configured, keep the service running (so /health
        # works) but fail clearly on the first analysis request.
        self._client = client
        if self._client is None and self._api_key:
            self._client = OpenAI(
                api_key=self._api_key,
                timeout=timeout_seconds,
                max_retries=0,
            )

    @property
    def model(self) -> str:
        return self._model

    def analyze(self, *, image_data_url: str, question: str) -> ModelAnswer:
        if self._client is None:
            raise ProviderNotConfiguredError(
                "The vision provider is not configured. Set OPENAI_API_KEY."
            )

        try:
            response = self._client.responses.create(
                model=self._model,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": question},
                            {
                                "type": "input_image",
                                "image_url": image_data_url,
                                "detail": self._detail,
                            },
                        ],
                    }
                ],
            )
        except APITimeoutError as exc:
            logger.warning("OpenAI vision request timed out")
            raise ProviderTimeoutError("The vision provider timed out.") from exc
        except (AuthenticationError, PermissionDeniedError) as exc:
            logger.warning("OpenAI rejected the configured credentials")
            raise ProviderAuthError(
                "The vision provider rejected the configured credentials."
            ) from exc
        except RateLimitError as exc:
            logger.warning("OpenAI vision request was rate limited")
            raise ProviderRateLimitError(
                "The vision provider is temporarily rate limited. Try again shortly."
            ) from exc
        except APIConnectionError as exc:
            logger.warning("Could not connect to the OpenAI API")
            raise ProviderUnavailableError(
                "The vision provider is unreachable. Check the network and try again."
            ) from exc
        except APIStatusError as exc:
            status = getattr(exc, "status_code", None)
            logger.warning("OpenAI vision request failed with status %s", status)
            if status in (401, 403):
                raise ProviderAuthError(
                    "The vision provider rejected the configured credentials."
                ) from exc
            if status == 429:
                raise ProviderRateLimitError(
                    "The vision provider is temporarily rate limited. Try again shortly."
                ) from exc
            if status is not None and status >= 500:
                raise ProviderUnavailableError(
                    "The vision provider is temporarily unavailable."
                ) from exc
            raise ProviderError(
                "The vision provider could not process this request."
            ) from exc
        except OpenAIError as exc:
            logger.warning("Unexpected OpenAI client error: %s", type(exc).__name__)
            raise ProviderError("The vision provider request failed.") from exc

        answer = getattr(response, "output_text", None)
        if not isinstance(answer, str) or not answer.strip():
            logger.warning("OpenAI returned an empty or missing answer")
            raise ProviderResponseError("The vision model returned no answer.")

        response_model = getattr(response, "model", None)
        model_identifier = (
            response_model if isinstance(response_model, str) and response_model
            else self._model
        )
        return ModelAnswer(answer=answer.strip(), model=model_identifier)
