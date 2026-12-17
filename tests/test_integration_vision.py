"""Opt-in real vision-provider integration test.

This test spends real API credits. It is skipped unless BOTH conditions hold:

* ``RUN_REAL_VISION_TEST=1`` is set in the environment.
* The selected provider API key is present (DeepSeek by default).

It never prints or returns the API key.
"""

from __future__ import annotations

import os
from io import BytesIO

import pytest
from PIL import Image

from app.config import Settings
from app.vision.factory import build_engine

RUN_REAL_TEST = os.getenv("RUN_REAL_VISION_TEST") == "1"


def _sample_png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (64, 64), (220, 20, 60)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.integration
@pytest.mark.skipif(
    not RUN_REAL_TEST,
    reason="Set RUN_REAL_VISION_TEST=1 to run the paid real-API test.",
)
def test_real_openai_vision_round_trip() -> None:
    settings = Settings.from_env()
    if not settings.model_configured:
        pytest.skip("Configured provider API key is required for the real integration test.")

    engine = build_engine(settings)
    result = engine.analyze(
        _sample_png(),
        "What colour is this image? Answer in one short sentence.",
    )

    assert result.answer.strip()
    assert result.model
    assert result.latency_ms >= 0
