"""Credential handling for RTSP camera streams.

Passwords are never stored or returned in plaintext. RTSP userinfo is removed
from stored URLs and encrypted as a JSON credential payload. The cipher is
isolated behind this module so a future KMS/secret-manager adapter can replace
it without changing the camera service or API contracts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit, urlunsplit

from cryptography.fernet import Fernet, InvalidToken

from backend.app.core.exceptions import InvalidCameraInputError

ALLOWED_RTSP_SCHEMES = frozenset({"rtsp", "rtsps"})


@dataclass(frozen=True)
class ParsedRTSP:
    """Sanitized RTSP URL plus optional credentials extracted from userinfo."""

    url: str
    username: str | None
    password: str | None

    @property
    def has_credentials(self) -> bool:
        return self.username is not None or self.password is not None


class CredentialCipher:
    """Encrypt/decrypt the small JSON credential payload stored per camera."""

    def __init__(self, key: str) -> None:
        self._fernet = Fernet(key.encode())

    def encrypt(self, username: str, password: str) -> str:
        payload = json.dumps(
            {"username": username, "password": password},
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        return self._fernet.encrypt(payload).decode("ascii")

    def decrypt(self, token: str) -> tuple[str, str]:
        try:
            payload = json.loads(self._fernet.decrypt(token.encode("ascii")))
        except (InvalidToken, ValueError, TypeError) as exc:
            raise InvalidCameraInputError("Stored camera credentials could not be decrypted.") from exc
        username = payload.get("username")
        password = payload.get("password")
        if not isinstance(username, str) or not isinstance(password, str):
            raise InvalidCameraInputError("Stored camera credentials are malformed.")
        return username, password


def parse_rtsp_url(value: str) -> ParsedRTSP:
    """Validate an RTSP URL and return a credential-free URL.

    Userinfo is extracted for encrypted storage and removed from the URL that
    is persisted and returned by the API. Query parameters are preserved
    because some cameras use RTSP query paths for channel selection.
    """

    candidate = value.strip()
    if not candidate:
        raise InvalidCameraInputError("RTSP URL must not be empty.")
    if any(character.isspace() for character in candidate):
        raise InvalidCameraInputError("RTSP URL must not contain whitespace.")

    parts = urlsplit(candidate)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_RTSP_SCHEMES:
        raise InvalidCameraInputError("RTSP URL must use the rtsp:// or rtsps:// scheme.")
    if not parts.hostname:
        raise InvalidCameraInputError("RTSP URL must include a hostname.")
    try:
        port = parts.port
    except ValueError as exc:
        raise InvalidCameraInputError("RTSP URL contains an invalid port.") from exc

    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port else host

    username = unquote(parts.username) if parts.username is not None else None
    password = unquote(parts.password) if parts.password is not None else None
    sanitized = urlunsplit((scheme, netloc, parts.path or "", parts.query, ""))
    return ParsedRTSP(url=sanitized, username=username, password=password)
