"""Shared adapter for OpenAI-compatible Responses APIs.

Both DeepSeek and OpenAI expose an OpenAI-compatible Responses endpoint. The
provider subclasses only supply the base URL, default model and identifying
metadata; error translation and request shape live here.
"""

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
    ProviderError,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from .base import ModelAnswer

logger = logging.getLogger(__name__)

GROUNDING_INSTRUCTIONS = (
    "You are a careful visual assistant. Answer using only what is visible in "
    "the image and the user-supplied location/context. Never invent a place, "
    "person, product, or landmark name. If you are not confident about a "
    "specific identification, say so explicitly and describe what you can "
    "observe instead.\n\n"
    "The location context describes the user's approximate current connection "
    "location, not necessarily where the photo was taken. Photos may be travel "
    "photos, destination photos, or shared images from elsewhere. Use the "
    "location context as a strong hint when the image lacks distinctive "
    "evidence. If the image clearly shows a uniquely recognizable landmark, "
    "identify it even if it differs from the location context, and mention the "
    "mismatch. Do not name a less distinctive landmark in another country "
    "merely because it looks similar; when visual evidence is weak or "
    "ambiguous, prefer a cautious description over a confident name. Natural "
    "landmarks such as waterfalls are especially easy to confuse across "
    "countries; require strong evidence before naming one.\n\n"
    "Keep the answer concise. You may use simple Markdown (bold text, bullet "
    "lists) for readability."
)


class OpenAICompatibleModelClient:
    """Call an OpenAI-compatible Responses API with an image and a question.

    The model, base URL and detail level are supplied by configuration. This
    client never falls back to a different model or provider.
    """

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str | None = None,
        detail: str = "auto",
        timeout_seconds: float = 60.0,
        client: Any | None = None,
        provider_name: str = "OpenAI-compatible",
        api_key_env_var: str = "VISION_API_KEY",
        tools: list[dict[str, Any]] | None = None,
        instructions: str | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("A model identifier is required")
        self._model = model
        self._detail = detail
        self._provider_name = provider_name
        self._api_key_env_var = api_key_env_var
        self._api_key = (api_key or "").strip() or None
        self._tools = list(tools) if tools else None
        self._instructions = instructions or GROUNDING_INSTRUCTIONS
        # When no key is configured, keep the service running (so /health
        # works) but fail clearly on the first analysis request.
        self._client = client
        if self._client is None and self._api_key:
            options: dict[str, Any] = {
                "api_key": self._api_key,
                "timeout": timeout_seconds,
                "max_retries": 0,
            }
            if base_url:
                options["base_url"] = base_url
            self._client = OpenAI(**options)

    @property
    def model(self) -> str:
        return self._model

    def analyze(
        self,
        *,
        image_data_url: str,
        question: str,
        context: str | None = None,
    ) -> ModelAnswer:
        if self._client is None:
            raise ProviderNotConfiguredError(
                f"The {self._provider_name} vision provider is not configured. "
                f"Set {self._api_key_env_var}."
            )

        user_text = question
        if context:
            user_text = f"{question}\n\nAdditional context from the user:\n{context}"

        request: dict[str, Any] = {
            "model": self._model,
            "instructions": self._instructions,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": user_text},
                        {
                            "type": "input_image",
                            "image_url": image_data_url,
                            "detail": self._detail,
                        },
                    ],
                }
            ],
        }
        if self._tools:
            request["tools"] = self._tools

        try:
            response = self._client.responses.create(**request)
        except APITimeoutError as exc:
            logger.warning("%s vision request timed out", self._provider_name)
            raise ProviderTimeoutError("The vision provider timed out.") from exc
        except (AuthenticationError, PermissionDeniedError) as exc:
            logger.warning("%s rejected the configured credentials", self._provider_name)
            raise ProviderAuthError(
                "The vision provider rejected the configured credentials."
            ) from exc
        except RateLimitError as exc:
            logger.warning("%s vision request was rate limited", self._provider_name)
            raise ProviderRateLimitError(
                "The vision provider is temporarily rate limited. Try again shortly."
            ) from exc
        except APIConnectionError as exc:
            logger.warning("Could not connect to the %s API", self._provider_name)
            raise ProviderUnavailableError(
                "The vision provider is unreachable. Check the network and try again."
            ) from exc
        except APIStatusError as exc:
            status = getattr(exc, "status_code", None)
            logger.warning(
                "%s vision request failed with status %s", self._provider_name, status
            )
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
            logger.warning(
                "Unexpected %s client error: %s",
                self._provider_name,
                type(exc).__name__,
            )
            raise ProviderError("The vision provider request failed.") from exc

        answer = getattr(response, "output_text", None)
        if not isinstance(answer, str) or not answer.strip():
            logger.warning("%s returned an empty or missing answer", self._provider_name)
            raise ProviderResponseError("The vision model returned no answer.")

        response_model = getattr(response, "model", None)
        model_identifier = (
            response_model if isinstance(response_model, str) and response_model
            else self._model
        )
        return ModelAnswer(answer=answer.strip(), model=model_identifier)
