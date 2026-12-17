"""Tests for IP-based approximate location (no real network calls)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from app.config import Settings
from app.location import (
    MAX_LOCATION_CONTEXT_CHARS,
    IpLocationResolver,
    build_location_resolver,
)


def payload(**overrides: Any) -> dict[str, Any]:
    data = {
        "ip": "8.8.8.8",
        "success": True,
        "city": "San Jose",
        "region": "California",
        "country": "United States",
        "country_code": "US",
    }
    data.update(overrides)
    return data


def make_resolver(
    handler,
    *,
    clock=lambda: 0.0,
    ttl: int = 60,
    self_endpoint: str | None = "https://ipwho.is/",
) -> IpLocationResolver:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return IpLocationResolver(
        endpoint_template="https://ipwho.is/{ip}",
        timeout_seconds=2.0,
        cache_ttl_seconds=ttl,
        self_endpoint=self_endpoint,
        client=client,
        clock=clock,
    )


def test_public_ip_returns_a_short_location_hint() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json=payload())

    hint = make_resolver(handler).resolve("8.8.8.8")

    assert seen == ["https://ipwho.is/8.8.8.8"]
    assert hint is not None
    assert hint.startswith("Approximate location of the user's current connection inferred from the request IP:")
    assert "San Jose, California, United States" in hint
    assert len(hint) <= MAX_LOCATION_CONTEXT_CHARS


@pytest.mark.parametrize(
    "ip",
    ["127.0.0.1", "10.0.0.1", "192.168.1.20", "::1", "not-an-ip", "", None],
)
def test_private_loopback_and_invalid_ips_are_never_sent(ip: str | None) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network should not be used for non-public IPs")

    assert make_resolver(handler).resolve(ip) is None


def test_ipapi_style_country_name_is_supported() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "ip": "8.8.8.8",
                "city": "Mountain View",
                "region": "California",
                "country_name": "United States",
                "country_code": "US",
            },
        )

    hint = make_resolver(handler).resolve("8.8.8.8")
    assert hint is not None and "Mountain View, California, United States" in hint


def test_http_failure_returns_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    assert make_resolver(handler).resolve("8.8.8.8") is None


def test_invalid_json_returns_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    assert make_resolver(handler).resolve("8.8.8.8") is None


def test_provider_success_false_returns_none() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": False, "city": "Nowhere"})

    assert make_resolver(handler).resolve("8.8.8.8") is None


def test_successful_lookup_is_cached_until_ttl_expires() -> None:
    calls = 0
    now = {"value": 0.0}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=payload())

    resolver = make_resolver(handler, clock=lambda: now["value"], ttl=60)

    first = resolver.resolve("8.8.8.8")
    second = resolver.resolve("8.8.8.8")
    assert first == second is not None
    assert calls == 1

    now["value"] = 61.0
    resolver.resolve("8.8.8.8")
    assert calls == 2


def test_failed_lookup_is_not_cached() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503)
        return httpx.Response(200, json=payload())

    resolver = make_resolver(handler)

    assert resolver.resolve("8.8.8.8") is None
    assert resolver.resolve("8.8.8.8") is not None
    assert calls == 2


def test_loopback_can_fall_back_to_server_location_when_enabled() -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, json=payload(city="Addis Ababa", region="Addis Ababa", country="Ethiopia"))

    resolver = make_resolver(handler)

    hint = resolver.resolve_for_client("127.0.0.1", allow_server_fallback=True)

    assert urls == ["https://ipwho.is/"]
    assert hint is not None and "Addis Ababa, Ethiopia" in hint


def test_server_fallback_is_not_used_when_disabled() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("self endpoint should not be called")

    assert make_resolver(handler).resolve_for_client(
        "127.0.0.1", allow_server_fallback=False
    ) is None


def test_public_ip_lookup_failure_does_not_fall_back_to_server() -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if "8.8.8.8" in str(request.url):
            return httpx.Response(500)
        return httpx.Response(200, json=payload())

    assert make_resolver(handler).resolve_for_client(
        "8.8.8.8", allow_server_fallback=True
    ) is None
    assert urls == ["https://ipwho.is/8.8.8.8"]


def test_long_place_names_are_truncated_to_the_engine_limit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=payload(city="A" * 300, region="B" * 300, country="C" * 300),
        )

    hint = make_resolver(handler).resolve("8.8.8.8")
    assert hint is not None
    assert len(hint) == MAX_LOCATION_CONTEXT_CHARS


def test_build_location_resolver_respects_the_disable_switch() -> None:
    assert build_location_resolver(Settings(ip_location_enabled=False)) is None
    assert build_location_resolver(Settings(ip_location_enabled=True)) is not None
