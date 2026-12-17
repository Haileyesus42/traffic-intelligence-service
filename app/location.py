"""Approximate client location from an IP address.

This module exists so a wearable/API client does not have to ask the user to
type a location. It deliberately treats the result as a coarse hint, never as
precise GPS. Lookup failures are non-fatal: the vision request continues
without location context.

Privacy notes:
- Private, loopback and other non-global addresses are never sent to the
  provider. In local development they can fall back to locating the server's
  own public IP, if that is enabled.
- The cache is keyed by a SHA-256 hash of the address, not the raw IP.
- The raw IP is not logged; only a provider error type is logged.
- The provider receives the IP (that is how it locates the caller), so
  operators must decide whether that third-party request is acceptable.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import threading
import time
from typing import Any, Callable

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

MAX_LOCATION_CONTEXT_CHARS = 400
USER_AGENT = "umojee-vision-lab/0.1"
_SERVER_CACHE_KEY = hashlib.sha256(b"server").hexdigest()


def _clean(value: Any) -> str:
    return str(value).strip() if isinstance(value, str) else ""


def _normalize_public_ip(ip: str | None) -> str | None:
    if not ip or not isinstance(ip, str):
        return None
    try:
        address = ipaddress.ip_address(ip.strip())
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if not address.is_global:
        return None
    return str(address)


def _format_location(data: dict[str, Any]) -> str | None:
    """Build a short hint from ipwho.is / ipapi.co style payloads."""
    if data.get("success") is False:
        return None
    city = _clean(data.get("city"))
    region = _clean(data.get("region"))
    country = _clean(data.get("country_name")) or _clean(data.get("country"))
    parts: list[str] = []
    seen: set[str] = set()
    for part in (city, region, country):
        key = part.casefold()
        if part and key not in seen:
            parts.append(part)
            seen.add(key)
    if not parts:
        return None
    hint = (
        "Approximate location of the user's current connection inferred from "
        "the request IP: "
        + ", ".join(parts)
        + ". This is a coarse guess and the photo may be from somewhere else "
        "(for example a travel photo). Use it only as a location hint."
    )
    return hint[:MAX_LOCATION_CONTEXT_CHARS]


class IpLocationResolver:
    """Resolve a public client IP to a coarse location hint.

    Results are cached in memory for ``cache_ttl_seconds``. Failed lookups are
    not cached, so a temporary provider outage does not pin "no location" for
    hours.
    """

    def __init__(
        self,
        *,
        endpoint_template: str,
        timeout_seconds: float = 3.0,
        cache_ttl_seconds: int = 21600,
        self_endpoint: str | None = None,
        client: httpx.Client | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if "{ip}" not in endpoint_template:
            raise ValueError("endpoint_template must contain the {ip} placeholder")
        self._endpoint_template = endpoint_template
        self._self_endpoint = self_endpoint
        self._timeout_seconds = timeout_seconds
        self._cache_ttl_seconds = cache_ttl_seconds
        self._client = client
        self._clock = clock
        self._cache: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()

    def resolve(self, ip: str | None) -> str | None:
        """Resolve a public client IP; private/loopback addresses return None."""
        return self.resolve_for_client(ip, allow_server_fallback=False)

    def resolve_for_client(
        self,
        ip: str | None,
        *,
        allow_server_fallback: bool = False,
    ) -> str | None:
        """Resolve a client IP, optionally falling back to the server's own IP.

        The fallback is intended for local development or single-user lab
        setups where the caller is on loopback/private address space. It must
        not be treated as the user's precise location.
        """
        normalized = _normalize_public_ip(ip)
        if normalized is not None:
            return self._resolve_cached(
                cache_key=hashlib.sha256(normalized.encode("ascii")).hexdigest(),
                url=self._endpoint_template.format(ip=normalized),
            )
        if allow_server_fallback and self._self_endpoint:
            return self._resolve_cached(
                cache_key=_SERVER_CACHE_KEY,
                url=self._self_endpoint,
            )
        return None

    def _resolve_cached(self, *, cache_key: str, url: str) -> str | None:
        now = self._clock()
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None and now < cached[0]:
                return cached[1]

        hint = self._lookup(url)
        if hint is None:
            return None
        if self._cache_ttl_seconds > 0:
            with self._lock:
                self._cache[cache_key] = (now + self._cache_ttl_seconds, hint)
        return hint

    def _lookup(self, url: str) -> str | None:
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
        try:
            if self._client is not None:
                response = self._client.get(
                    url, headers=headers, timeout=self._timeout_seconds
                )
            else:
                with httpx.Client(timeout=self._timeout_seconds) as client:
                    response = client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("IP geolocation lookup failed: %s", type(exc).__name__)
            return None
        if not isinstance(data, dict):
            return None
        return _format_location(data)


def build_location_resolver(settings: Settings) -> IpLocationResolver | None:
    """Build the configured resolver, or None when location lookup is disabled."""
    if not settings.ip_location_enabled:
        return None
    return IpLocationResolver(
        endpoint_template=settings.ip_location_endpoint,
        timeout_seconds=settings.ip_location_timeout_seconds,
        cache_ttl_seconds=settings.ip_location_cache_ttl_seconds,
        self_endpoint=(
            settings.ip_location_self_endpoint
            if settings.ip_location_fallback_to_server
            else None
        ),
    )
