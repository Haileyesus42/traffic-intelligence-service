"""OpenAI implementation of the vision model client.

OpenAI is an optional provider in this project; DeepSeek is the default. Both
use the same OpenAI-compatible Responses API adapter.
"""

from __future__ import annotations

from typing import Any

from .openai_compatible import OpenAICompatibleModelClient


class OpenAIModelClient(OpenAICompatibleModelClient):
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        base_url: str | None = None,
        detail: str = "auto",
        timeout_seconds: float = 60.0,
        client: Any | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            base_url=base_url,
            detail=detail,
            timeout_seconds=timeout_seconds,
            client=client,
            provider_name="OpenAI",
            api_key_env_var="OPENAI_API_KEY",
        )
