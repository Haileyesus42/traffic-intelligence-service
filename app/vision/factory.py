"""Factory that wires the default VisionEngine from configuration.

Kept outside the FastAPI module so the CLI can build the same engine without
importing the web framework.
"""

from __future__ import annotations

from app.config import Settings
from app.vision.engine import VisionEngine
from app.vision.image_processor import ImageProcessor
from app.vision.providers.openai_client import OpenAIModelClient


def build_engine(settings: Settings) -> VisionEngine:
    """Build the default VisionEngine (OpenAI provider + Pillow processor)."""
    processor = ImageProcessor(
        max_bytes=settings.max_image_bytes,
        max_dimension=settings.max_image_dimension,
        max_pixels=settings.max_image_pixels,
    )
    provider = OpenAIModelClient(
        api_key=settings.openai_api_key,
        model=settings.vision_model,
        detail=settings.vision_detail,
        timeout_seconds=settings.timeout_seconds,
    )
    return VisionEngine(provider=provider, image_processor=processor)
