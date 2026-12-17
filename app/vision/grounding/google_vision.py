"""Google Cloud Vision grounding (landmark + web detection).

This is an optional provider. It sends the already-processed image to Google
Cloud Vision and returns a compact context of candidate landmarks/labels for
the vision model. It is disabled by default and requires a Google Cloud API
key with the Vision API enabled.
"""

from __future__ import annotations

import base64
import logging
import re
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

MAX_GROUNDING_CONTEXT_CHARS = 700
USER_AGENT = "umojee-vision-lab/0.1"
_WHITESPACE = re.compile(r"\s+")


def _clean_label(value: Any, max_length: int = 80) -> str:
    if not isinstance(value, str):
        return ""
    text = _WHITESPACE.sub(" ", value).strip()
    if not text:
        return ""
    if len(text) > max_length:
        return text[:max_length].rstrip() + "…"
    return text


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            result.append(item)
    return result


def format_grounding(result: dict[str, Any]) -> str | None:
    """Turn one Cloud Vision response into a compact hint string."""
    landmarks = _unique(
        [
            _clean_label(annotation.get("description"))
            for annotation in (result.get("landmarkAnnotations") or [])[:3]
            if isinstance(annotation, dict)
        ]
    )
    web = result.get("webDetection")
    best_guesses: list[str] = []
    web_entities: list[str] = []
    matching_pages: list[str] = []
    if isinstance(web, dict):
        best_guesses = _unique(
            [
                _clean_label(label.get("label"))
                for label in (web.get("bestGuessLabels") or [])[:3]
                if isinstance(label, dict)
            ]
        )
        web_entities = _unique(
            [
                _clean_label(entity.get("description"))
                for entity in (web.get("webEntities") or [])[:5]
                if isinstance(entity, dict)
            ]
        )
        if not best_guesses and not web_entities:
            matching_pages = _unique(
                [
                    _clean_label(page.get("pageTitle"))
                    for page in (web.get("pagesWithMatchingImages") or [])[:3]
                    if isinstance(page, dict)
                ]
            )

    parts: list[str] = []
    if landmarks:
        parts.append("Landmark candidates: " + "; ".join(landmarks))
    if best_guesses:
        parts.append("Best-guess labels: " + "; ".join(best_guesses))
    if web_entities:
        parts.append("Web entities: " + "; ".join(web_entities))
    if matching_pages:
        parts.append("Matching pages: " + "; ".join(matching_pages))
    if not parts:
        return None
    text = (
        "Visual search candidates from Google Cloud Vision (hints, not proof): "
        + " | ".join(parts)
    )
    return text[:MAX_GROUNDING_CONTEXT_CHARS]


class GoogleVisionGroundingProvider:
    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        timeout_seconds: float = 5.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._endpoint = endpoint
        self._timeout_seconds = timeout_seconds
        self._client = client

    def ground(self, *, image_bytes: bytes, media_type: str) -> str | None:
        if not self._api_key or not image_bytes:
            return None
        payload = {
            "requests": [
                {
                    "image": {
                        "content": base64.b64encode(image_bytes).decode("ascii")
                    },
                    "features": [
                        {"type": "LANDMARK_DETECTION", "maxResults": 3},
                        {"type": "WEB_DETECTION", "maxResults": 5},
                    ],
                }
            ]
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        try:
            if self._client is not None:
                response = self._client.post(
                    self._endpoint,
                    params={"key": self._api_key},
                    headers=headers,
                    json=payload,
                    timeout=self._timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self._timeout_seconds) as client:
                    response = client.post(
                        self._endpoint,
                        params={"key": self._api_key},
                        headers=headers,
                        json=payload,
                    )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Google Vision grounding failed: %s", type(exc).__name__)
            return None
        if not isinstance(data, dict):
            return None
        responses = data.get("responses")
        if not isinstance(responses, list) or not responses:
            return None
        first = responses[0]
        if not isinstance(first, dict) or first.get("error"):
            return None
        return format_grounding(first)


def build_visual_grounding(settings: Settings) -> GoogleVisionGroundingProvider | None:
    """Build the optional Google grounding provider.

    Returns None unless explicitly enabled and an API key is configured.
    """
    if not settings.google_vision_enabled:
        return None
    if not settings.google_vision_api_key:
        logger.warning(
            "GOOGLE_VISION_ENABLED is true but GOOGLE_CLOUD_VISION_API_KEY is missing; "
            "visual grounding is disabled."
        )
        return None
    return GoogleVisionGroundingProvider(
        api_key=settings.google_vision_api_key,
        endpoint=settings.google_vision_endpoint,
        timeout_seconds=settings.google_vision_timeout_seconds,
    )
