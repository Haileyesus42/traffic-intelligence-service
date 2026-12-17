"""Tests for the optional Google Cloud Vision grounding provider."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx

from app.config import Settings
from app.vision.grounding.google_vision import (
    MAX_GROUNDING_CONTEXT_CHARS,
    GoogleVisionGroundingProvider,
    build_visual_grounding,
    format_grounding,
)


def sample_result(**overrides: Any) -> dict[str, Any]:
    result = {
        "landmarkAnnotations": [
            {"description": "Blue Nile Falls", "score": 0.91, "locations": []}
        ],
        "webDetection": {
            "bestGuessLabels": [{"label": "Blue Nile Falls"}],
            "webEntities": [
                {"description": "Tis Abay"},
                {"description": "Blue Nile"},
            ],
        },
    }
    result.update(overrides)
    return result


def test_landmark_and_web_results_are_formatted_compactly() -> None:
    text = format_grounding(sample_result())

    assert text is not None
    assert text.startswith("Visual search candidates from Google Cloud Vision")
    assert "Landmark candidates: Blue Nile Falls" in text
    assert "Best-guess labels: Blue Nile Falls" in text
    assert "Web entities: Tis Abay; Blue Nile" in text
    assert len(text) <= MAX_GROUNDING_CONTEXT_CHARS


def test_empty_result_returns_none() -> None:
    assert format_grounding({}) is None
    assert format_grounding({"webDetection": {}}) is None


def test_matching_page_titles_are_used_only_as_a_fallback() -> None:
    payload = {
        "webDetection": {
            "pagesWithMatchingImages": [
                {"pageTitle": "Blue Nile Falls - Wikipedia"}
            ]
        }
    }
    text = format_grounding(payload)
    assert text is not None
    assert "Matching pages: Blue Nile Falls - Wikipedia" in text

    # If entities exist, matching page titles are not needed.
    payload["webDetection"]["webEntities"] = [{"description": "Blue Nile"}]
    text2 = format_grounding(payload)
    assert text2 is not None
    assert "Matching pages" not in text2


def test_duplicate_and_long_labels_are_bounded() -> None:
    long_name = "Very " * 60
    payload = {
        "landmarkAnnotations": [
            {"description": "Blue Nile Falls"},
            {"description": "Blue Nile Falls"},
            {"description": long_name},
        ]
    }
    text = format_grounding(payload)
    assert text is not None
    assert text.count("Blue Nile Falls") == 1
    assert len(text) <= MAX_GROUNDING_CONTEXT_CHARS


def test_provider_sends_both_features_and_the_image() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["key"] = request.url.params.get("key")
        seen["path"] = request.url.path
        body = json.loads(request.content)
        seen["body"] = body
        return httpx.Response(200, json={"responses": [sample_result()]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GoogleVisionGroundingProvider(
        api_key="test-google-key",
        endpoint="https://vision.googleapis.com/v1/images:annotate",
        client=client,
    )

    hint = provider.ground(
        image_bytes=b"processed-image-bytes", media_type="image/png"
    )

    assert hint is not None and "Blue Nile Falls" in hint
    assert seen["key"] == "test-google-key"
    assert seen["path"] == "/v1/images:annotate"
    request = seen["body"]["requests"][0]
    assert request["image"]["content"] == base64.b64encode(
        b"processed-image-bytes"
    ).decode("ascii")
    assert [feature["type"] for feature in request["features"]] == [
        "LANDMARK_DETECTION",
        "WEB_DETECTION",
    ]


def test_provider_http_failure_returns_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GoogleVisionGroundingProvider(
        api_key="test-google-key",
        endpoint="https://vision.googleapis.com/v1/images:annotate",
        client=client,
    )
    assert provider.ground(image_bytes=b"x", media_type="image/png") is None


def test_provider_response_error_returns_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"responses": [{"error": {"code": 403, "message": "denied"}}]}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = GoogleVisionGroundingProvider(
        api_key="test-google-key",
        endpoint="https://vision.googleapis.com/v1/images:annotate",
        client=client,
    )
    assert provider.ground(image_bytes=b"x", media_type="image/png") is None


def test_build_visual_grounding_requires_enable_and_key() -> None:
    assert build_visual_grounding(Settings(google_vision_enabled=False)) is None
    assert build_visual_grounding(Settings(google_vision_enabled=True)) is None

    provider = build_visual_grounding(
        Settings(google_vision_enabled=True, google_vision_api_key="test-google-key")
    )
    assert isinstance(provider, GoogleVisionGroundingProvider)
