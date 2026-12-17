"""Factory that wires the default VisionEngine from configuration.

Kept outside the FastAPI module so the CLI can build the same engine without
importing the web framework.
"""

from __future__ import annotations

from app.config import ConfigurationError, Settings
from app.vision.engine import VisionEngine
from app.vision.grounding.google_vision import build_visual_grounding
from app.vision.image_processor import ImageProcessor
from app.vision.providers.deepseek_client import DeepSeekModelClient
from app.vision.providers.openai_client import OpenAIModelClient


def build_engine(settings: Settings) -> VisionEngine:
    """Build the default VisionEngine for the configured provider."""
    processor = ImageProcessor(
        max_bytes=settings.max_image_bytes,
        max_dimension=settings.max_image_dimension,
        max_pixels=settings.max_image_pixels,
    )

    if settings.vision_provider == "deepseek":
        provider = DeepSeekModelClient(
            api_key=settings.deepseek_api_key,
            model=settings.vision_model,
            base_url=settings.deepseek_base_url,
            detail=settings.vision_detail,
            timeout_seconds=settings.timeout_seconds,
            web_search=settings.vision_web_search_enabled,
        )
    elif settings.vision_provider == "openai":
        provider = OpenAIModelClient(
            api_key=settings.openai_api_key,
            model=settings.vision_model,
            base_url=settings.openai_base_url,
            detail=settings.vision_detail,
            timeout_seconds=settings.timeout_seconds,
        )
    else:
        raise ConfigurationError(
            f"Unsupported vision provider: {settings.vision_provider}"
        )

    return VisionEngine(
        provider=provider,
        image_processor=processor,
        visual_grounding=build_visual_grounding(settings),
    )
