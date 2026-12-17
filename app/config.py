"""Application configuration loaded from the environment.

Configuration lives outside source code. Secrets are never logged or returned
in API responses. DeepSeek is the default vision provider; the OpenAI-compatible
adapter is kept as an optional provider behind the same ModelClient contract.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PROVIDER = "deepseek"
SUPPORTED_PROVIDERS = frozenset({"deepseek", "openai"})
# DeepSeek V4.1 Flash is exposed under this API model id and supports images.
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_OPENAI_MODEL = "gpt-6.3-astra"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_DETAIL = "auto"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_IMAGE_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_IMAGE_DIMENSION = 2048
DEFAULT_MAX_IMAGE_PIXELS = 40_000_000
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_IP_LOCATION_ENABLED = True
DEFAULT_IP_LOCATION_ENDPOINT = "https://ipwho.is/{ip}"
DEFAULT_IP_LOCATION_TIMEOUT_SECONDS = 3.0
DEFAULT_IP_LOCATION_CACHE_TTL_SECONDS = 21600
DEFAULT_TRUST_PROXY_HEADERS = False
DEFAULT_IP_LOCATION_FALLBACK_TO_SERVER = True
DEFAULT_IP_LOCATION_SELF_ENDPOINT = "https://ipwho.is/"
DEFAULT_GOOGLE_VISION_ENABLED = False
DEFAULT_GOOGLE_VISION_ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"
DEFAULT_GOOGLE_VISION_TIMEOUT_SECONDS = 5.0
DEFAULT_VISION_WEB_SEARCH_ENABLED = True
ALLOWED_DETAIL_LEVELS = frozenset({"auto", "low", "high", "original"})


class ConfigurationError(ValueError):
    """Raised when an environment variable has an invalid value."""


def _read_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} must be true or false")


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

    vision_provider: str = DEFAULT_PROVIDER
    vision_model: str = DEFAULT_DEEPSEEK_MODEL
    vision_detail: str = DEFAULT_DETAIL
    vision_web_search_enabled: bool = DEFAULT_VISION_WEB_SEARCH_ENABLED
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    max_image_dimension: int = DEFAULT_MAX_IMAGE_DIMENSION
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS

    deepseek_api_key: str | None = None
    deepseek_base_url: str = DEFAULT_DEEPSEEK_BASE_URL
    openai_api_key: str | None = None
    openai_base_url: str = DEFAULT_OPENAI_BASE_URL

    ip_location_enabled: bool = DEFAULT_IP_LOCATION_ENABLED
    ip_location_endpoint: str = DEFAULT_IP_LOCATION_ENDPOINT
    ip_location_timeout_seconds: float = DEFAULT_IP_LOCATION_TIMEOUT_SECONDS
    ip_location_cache_ttl_seconds: int = DEFAULT_IP_LOCATION_CACHE_TTL_SECONDS
    trust_proxy_headers: bool = DEFAULT_TRUST_PROXY_HEADERS
    ip_location_fallback_to_server: bool = DEFAULT_IP_LOCATION_FALLBACK_TO_SERVER
    ip_location_self_endpoint: str = DEFAULT_IP_LOCATION_SELF_ENDPOINT

    google_vision_enabled: bool = DEFAULT_GOOGLE_VISION_ENABLED
    google_vision_api_key: str | None = None
    google_vision_endpoint: str = DEFAULT_GOOGLE_VISION_ENDPOINT
    google_vision_timeout_seconds: float = DEFAULT_GOOGLE_VISION_TIMEOUT_SECONDS

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT

    def __post_init__(self) -> None:
        if self.vision_provider not in SUPPORTED_PROVIDERS:
            raise ConfigurationError(
                "VISION_PROVIDER must be one of: "
                + ", ".join(sorted(SUPPORTED_PROVIDERS))
            )
        if not self.vision_model or not self.vision_model.strip():
            raise ConfigurationError("VISION_MODEL must not be empty")
        if self.vision_detail not in ALLOWED_DETAIL_LEVELS:
            raise ConfigurationError(
                "VISION_DETAIL must be one of: "
                + ", ".join(sorted(ALLOWED_DETAIL_LEVELS))
            )
        if self.timeout_seconds <= 0:
            raise ConfigurationError("VISION_TIMEOUT_SECONDS must be greater than 0")
        if self.max_image_bytes <= 0:
            raise ConfigurationError("MAX_IMAGE_BYTES must be greater than 0")
        if self.max_image_dimension <= 0:
            raise ConfigurationError("MAX_IMAGE_DIMENSION must be greater than 0")
        if self.max_image_pixels <= 0:
            raise ConfigurationError("MAX_IMAGE_PIXELS must be greater than 0")
        if not self.deepseek_base_url.startswith(("http://", "https://")):
            raise ConfigurationError("DEEPSEEK_BASE_URL must be an http(s) URL")
        if not self.openai_base_url.startswith(("http://", "https://")):
            raise ConfigurationError("OPENAI_BASE_URL must be an http(s) URL")
        if not self.ip_location_endpoint.startswith(("http://", "https://")):
            raise ConfigurationError("IP_LOCATION_ENDPOINT must be an http(s) URL")
        if "{ip}" not in self.ip_location_endpoint:
            raise ConfigurationError("IP_LOCATION_ENDPOINT must contain the {ip} placeholder")
        if self.ip_location_timeout_seconds <= 0:
            raise ConfigurationError("IP_LOCATION_TIMEOUT_SECONDS must be greater than 0")
        if self.ip_location_cache_ttl_seconds < 0:
            raise ConfigurationError("IP_LOCATION_CACHE_TTL_SECONDS must not be negative")
        if not self.ip_location_self_endpoint.startswith(("http://", "https://")):
            raise ConfigurationError("IP_LOCATION_SELF_ENDPOINT must be an http(s) URL")
        if not self.google_vision_endpoint.startswith(("http://", "https://")):
            raise ConfigurationError("GOOGLE_VISION_ENDPOINT must be an http(s) URL")
        if self.google_vision_timeout_seconds <= 0:
            raise ConfigurationError("GOOGLE_VISION_TIMEOUT_SECONDS must be greater than 0")
        if not (1 <= self.port <= 65535):
            raise ConfigurationError("PORT must be between 1 and 65535")

    @property
    def api_key(self) -> str | None:
        """API key for the selected provider. Never expose this value."""
        if self.vision_provider == "openai":
            return self.openai_api_key
        return self.deepseek_api_key

    @property
    def base_url(self) -> str:
        """Base URL for the selected provider."""
        if self.vision_provider == "openai":
            return self.openai_base_url
        return self.deepseek_base_url

    @property
    def model_configured(self) -> bool:
        """True when an API key is present for the selected provider."""
        return bool(self.api_key and self.api_key.strip())

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        source = os.environ if env is None else env
        provider = (source.get("VISION_PROVIDER") or DEFAULT_PROVIDER).strip().lower()
        model = (source.get("VISION_MODEL") or "").strip()
        if not model:
            model = (
                DEFAULT_OPENAI_MODEL
                if provider == "openai"
                else DEFAULT_DEEPSEEK_MODEL
            )
        return cls(
            vision_provider=provider,
            vision_model=model,
            vision_detail=(source.get("VISION_DETAIL") or DEFAULT_DETAIL).strip(),
            vision_web_search_enabled=_read_bool(
                source,
                "VISION_WEB_SEARCH_ENABLED",
                DEFAULT_VISION_WEB_SEARCH_ENABLED,
            ),
            timeout_seconds=float(
                _read_number(
                    source,
                    "VISION_TIMEOUT_SECONDS",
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
            deepseek_api_key=(source.get("DEEPSEEK_API_KEY") or "").strip() or None,
            deepseek_base_url=(source.get("DEEPSEEK_BASE_URL") or DEFAULT_DEEPSEEK_BASE_URL).strip(),
            openai_api_key=(source.get("OPENAI_API_KEY") or "").strip() or None,
            openai_base_url=(source.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL).strip(),
            ip_location_enabled=_read_bool(
                source, "IP_LOCATION_ENABLED", DEFAULT_IP_LOCATION_ENABLED
            ),
            ip_location_endpoint=(
                source.get("IP_LOCATION_ENDPOINT") or DEFAULT_IP_LOCATION_ENDPOINT
            ).strip(),
            ip_location_timeout_seconds=float(
                _read_number(
                    source,
                    "IP_LOCATION_TIMEOUT_SECONDS",
                    DEFAULT_IP_LOCATION_TIMEOUT_SECONDS,
                )
            ),
            ip_location_cache_ttl_seconds=int(
                _read_number(
                    source,
                    "IP_LOCATION_CACHE_TTL_SECONDS",
                    DEFAULT_IP_LOCATION_CACHE_TTL_SECONDS,
                    integer=True,
                    minimum=0,
                )
            ),
            trust_proxy_headers=_read_bool(
                source, "TRUST_PROXY_HEADERS", DEFAULT_TRUST_PROXY_HEADERS
            ),
            ip_location_fallback_to_server=_read_bool(
                source,
                "IP_LOCATION_FALLBACK_TO_SERVER",
                DEFAULT_IP_LOCATION_FALLBACK_TO_SERVER,
            ),
            ip_location_self_endpoint=(
                source.get("IP_LOCATION_SELF_ENDPOINT")
                or DEFAULT_IP_LOCATION_SELF_ENDPOINT
            ).strip(),
            google_vision_enabled=_read_bool(
                source, "GOOGLE_VISION_ENABLED", DEFAULT_GOOGLE_VISION_ENABLED
            ),
            google_vision_api_key=(
                source.get("GOOGLE_CLOUD_VISION_API_KEY")
                or source.get("GOOGLE_VISION_API_KEY")
                or ""
            ).strip()
            or None,
            google_vision_endpoint=(
                source.get("GOOGLE_VISION_ENDPOINT")
                or DEFAULT_GOOGLE_VISION_ENDPOINT
            ).strip(),
            google_vision_timeout_seconds=float(
                _read_number(
                    source,
                    "GOOGLE_VISION_TIMEOUT_SECONDS",
                    DEFAULT_GOOGLE_VISION_TIMEOUT_SECONDS,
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
