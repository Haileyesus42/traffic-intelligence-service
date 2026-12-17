"""FastAPI dependency accessors for application-scoped services."""

from __future__ import annotations

from fastapi import Request

from backend.app.core.security import CredentialCipher


def get_camera_cipher(request: Request) -> CredentialCipher:
    return request.app.state.credential_cipher
