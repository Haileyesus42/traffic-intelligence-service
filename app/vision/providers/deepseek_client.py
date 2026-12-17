"""DeepSeek implementation of the vision model client.

DeepSeek's V4.1 Flash vision model is exposed under the API model id
``deepseek-flash`` and accepts images through the OpenAI-compatible Responses
API at ``https://api.deepseek.com``.
"""

from __future__ import annotations

from typing import Any

from .openai_compatible import GROUNDING_INSTRUCTIONS, OpenAICompatibleModelClient

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"


class DeepSeekModelClient(OpenAICompatibleModelClient):
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = DEFAULT_DEEPSEEK_MODEL,
        base_url: str = DEFAULT_DEEPSEEK_BASE_URL,
        detail: str = "auto",
        timeout_seconds: float = 60.0,
        client: Any | None = None,
        web_search: bool = False,
    ) -> None:
        tools = [{"type": "deepseek_web_search"}] if web_search else None
        instructions = GROUNDING_INSTRUCTIONS
        if web_search:
            instructions += (
                "\n\nWeb search is available. Use it to verify uncertain place "
                "or landmark identifications, including image search when the "
                "message contains an image, and cite the sources you used."
            )
        super().__init__(
            api_key=api_key,
            model=model,
            base_url=base_url,
            detail=detail,
            timeout_seconds=timeout_seconds,
            client=client,
            provider_name="DeepSeek",
            api_key_env_var="DEEPSEEK_API_KEY",
            tools=tools,
            instructions=instructions,
        )
