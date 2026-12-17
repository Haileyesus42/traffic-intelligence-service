"""Tests for provider configuration and environment parsing."""

from __future__ import annotations

import pytest

from app.config import ConfigurationError, Settings


def test_defaults_to_deepseek_v4_1_flash_vision_model() -> None:
    settings = Settings.from_env({})

    assert settings.vision_provider == "deepseek"
    assert settings.vision_model == "deepseek-flash"
    assert settings.base_url == "https://api.deepseek.com"
    assert settings.model_configured is False


def test_deepseek_key_marks_the_provider_configured() -> None:
    settings = Settings.from_env({"DEEPSEEK_API_KEY": "test-key"})

    assert settings.api_key == "test-key"
    assert settings.model_configured is True


def test_provider_keys_are_kept_separate() -> None:
    deepseek = Settings.from_env(
        {"DEEPSEEK_API_KEY": "deepseek-key", "OPENAI_API_KEY": "openai-key"}
    )
    openai = Settings.from_env(
        {
            "VISION_PROVIDER": "openai",
            "DEEPSEEK_API_KEY": "deepseek-key",
            "OPENAI_API_KEY": "openai-key",
        }
    )

    assert deepseek.api_key == "deepseek-key"
    assert openai.api_key == "openai-key"
    assert openai.base_url == "https://api.openai.com/v1"


def test_model_can_be_overridden() -> None:
    settings = Settings.from_env({"VISION_MODEL": "deepseek-v4-pro"})

    assert settings.vision_model == "deepseek-v4-pro"


def test_custom_deepseek_base_url_is_used() -> None:
    settings = Settings.from_env(
        {"DEEPSEEK_BASE_URL": "https://proxy.example.test"}
    )

    assert settings.base_url == "https://proxy.example.test"


def test_invalid_provider_is_rejected() -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_env({"VISION_PROVIDER": "unknown"})


def test_invalid_number_is_rejected() -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_env({"MAX_IMAGE_BYTES": "not-a-number"})


def test_ip_location_settings_parse_from_environment() -> None:
    settings = Settings.from_env(
        {
            "IP_LOCATION_ENABLED": "false",
            "TRUST_PROXY_HEADERS": "true",
            "IP_LOCATION_ENDPOINT": "https://geo.example.test/{ip}",
            "IP_LOCATION_FALLBACK_TO_SERVER": "0",
        }
    )

    assert settings.ip_location_enabled is False
    assert settings.trust_proxy_headers is True
    assert settings.ip_location_endpoint == "https://geo.example.test/{ip}"
    assert settings.ip_location_fallback_to_server is False


def test_ip_location_endpoint_requires_an_ip_placeholder() -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_env({"IP_LOCATION_ENDPOINT": "https://geo.example.test/json"})


def test_invalid_boolean_is_rejected() -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_env({"IP_LOCATION_ENABLED": "maybe"})
