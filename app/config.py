"""Application configuration loaded from the environment.

Configuration lives outside source code. Secrets are never logged or returned
in API responses.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_DETAIL = "auto"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_IMAGE_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_IMAGE_DIMENSION = 2048
DEFAULT_MAX_IMAGE_PIXELS = 40_000_000
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
ALLOWED_DETAIL_LEVELS = frozenset({"auto", "low", "high", "original"})


class ConfigurationError(ValueError):
    """Raised when an environment variable has an invalid value."""


def _read_number(
    env: Mapping[str, str],
    name: str,
    default: float,
    *,
    integer: bool = False,
    minimum: float = 0,
) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw) if integer else float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number") from exc
    if value < minimum:
        raise ConfigurationError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class Settings:
    """Runtime settings.

    Instances can be built directly in tests, or from the environment via
    :meth:`from_env`.
    """

    openai_api_key: str | None = None
    vision_model: str = DEFAULT_MODEL
    vision_detail: str = DEFAULT_DETAIL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    max_image_dimension: int = DEFAULT_MAX_IMAGE_DIMENSION
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT

    def __post_init__(self) -> None:
        if not self.vision_model or not self.vision_model.strip():
            raise ConfigurationError("OPENAI_VISION_MODEL must not be empty")
        if self.vision_detail not in ALLOWED_DETAIL_LEVELS:
            raise ConfigurationError(
                "OPENAI_VISION_DETAIL must be one of: "
                + ", ".join(sorted(ALLOWED_DETAIL_LEVELS))
            )
        if self.timeout_seconds <= 0:
            raise ConfigurationError("OPENAI_TIMEOUT_SECONDS must be greater than 0")
        if self.max_image_bytes <= 0:
            raise ConfigurationError("MAX_IMAGE_BYTES must be greater than 0")
        if self.max_image_dimension <= 0:
            raise ConfigurationError("MAX_IMAGE_DIMENSION must be greater than 0")
        if self.max_image_pixels <= 0:
            raise ConfigurationError("MAX_IMAGE_PIXELS must be greater than 0")
        if not (1 <= self.port <= 65535):
            raise ConfigurationError("PORT must be between 1 and 65535")

    @property
    def model_configured(self) -> bool:
        """True when an API key is present. Never exposes the key itself."""
        return bool(self.openai_api_key and self.openai_api_key.strip())

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        return cls(
            openai_api_key=(source.get("OPENAI_API_KEY") or "").strip() or None,
            vision_model=(source.get("OPENAI_VISION_MODEL") or DEFAULT_MODEL).strip(),
            vision_detail=(source.get("OPENAI_VISION_DETAIL") or DEFAULT_DETAIL).strip(),
            timeout_seconds=float(
                _read_number(
                    source,
                    "OPENAI_TIMEOUT_SECONDS",
                    DEFAULT_TIMEOUT_SECONDS,
                )
            ),
            max_image_bytes=int(
                _read_number(
                    source,
                    "MAX_IMAGE_BYTES",
                    DEFAULT_MAX_IMAGE_BYTES,
                    integer=True,
                    minimum=1,
                )
            ),
            max_image_dimension=int(
                _read_number(
                    source,
                    "MAX_IMAGE_DIMENSION",
                    DEFAULT_MAX_IMAGE_DIMENSION,
                    integer=True,
                    minimum=1,
                )
            ),
            max_image_pixels=int(
                _read_number(
                    source,
                    "MAX_IMAGE_PIXELS",
                    DEFAULT_MAX_IMAGE_PIXELS,
                    integer=True,
                    minimum=1,
                )
            ),
            host=(source.get("HOST") or DEFAULT_HOST).strip(),
            port=int(
                _read_number(
                    source,
                    "PORT",
                    DEFAULT_PORT,
                    integer=True,
                    minimum=1,
                )
            ),
        )


def _load_dotenv_once() -> None:
    """Load the project-local .env without searching parent directories."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings loaded from the environment and `.env`."""
    _load_dotenv_once()
    return Settings.from_env()
