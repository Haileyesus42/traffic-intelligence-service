"""RTSP credential protection tests."""

from __future__ import annotations

from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.app.core.security import CredentialCipher
from backend.app.models.camera import Camera
from backend.tests.helpers import camera_payload

SECRET = "sup3r-secret-camera-password"


async def _stored_camera(db_engine, camera_id: str) -> Camera:
    session_factory = async_sessionmaker(
        db_engine, class_=AsyncSession, expire_on_commit=False
    )
    async with session_factory() as session:
        camera = await session.get(Camera, UUID(camera_id))
        assert camera is not None
        return camera


async def test_embedded_url_credentials_are_encrypted_and_removed(
    client: AsyncClient, db_engine, test_settings
) -> None:
    payload = camera_payload(
        name="Credential Camera",
        rtsp_main_url=f"rtsp://operator:{SECRET}@cameras.example.test:554/main",
        rtsp_sub_url=f"rtsp://operator:{SECRET}@cameras.example.test:554/sub",
    )

    response = await client.post("/api/v1/cameras", json=payload)

    assert response.status_code == 201
    body = response.json()
    assert body["rtsp_main_url"] == "rtsp://cameras.example.test:554/main"
    assert body["rtsp_sub_url"] == "rtsp://cameras.example.test:554/sub"
    assert body["has_rtsp_credentials"] is True
    assert SECRET not in response.text
    assert "rtsp_username" not in body
    assert "rtsp_password" not in body
    assert "encrypted_credentials" not in body
    assert "credential_ref" not in body

    stored = await _stored_camera(db_engine, body["id"])
    assert stored.encrypted_credentials is not None
    assert SECRET not in stored.encrypted_credentials
    assert SECRET not in stored.rtsp_main_url
    assert SECRET not in stored.rtsp_sub_url

    cipher = CredentialCipher(
        test_settings.credential_encryption_key.get_secret_value()
    )
    username, password = cipher.decrypt(stored.encrypted_credentials)
    assert username == "operator"
    assert password == SECRET


async def test_separate_credential_fields_are_encrypted_and_not_returned(
    client: AsyncClient, db_engine, test_settings
) -> None:
    payload = camera_payload(
        name="Field Credential Camera",
        rtsp_username="operator",
        rtsp_password=SECRET,
    )

    response = await client.post("/api/v1/cameras", json=payload)

    assert response.status_code == 201
    assert SECRET not in response.text
    assert "operator" not in response.json()["rtsp_main_url"]
    assert response.json()["has_rtsp_credentials"] is True

    stored = await _stored_camera(db_engine, response.json()["id"])
    cipher = CredentialCipher(
        test_settings.credential_encryption_key.get_secret_value()
    )
    assert cipher.decrypt(stored.encrypted_credentials) == ("operator", SECRET)


async def test_credential_ref_is_stored_but_never_returned(
    client: AsyncClient, db_engine
) -> None:
    payload = camera_payload(
        name="Vault Camera",
        credential_ref="vault://cameras/vault-camera",
    )

    response = await client.post("/api/v1/cameras", json=payload)

    assert response.status_code == 201
    assert response.json()["has_rtsp_credentials"] is True
    assert "credential_ref" not in response.json()
    assert "vault://" not in response.text
    stored = await _stored_camera(db_engine, response.json()["id"])
    assert stored.credential_ref == "vault://cameras/vault-camera"


async def test_credential_update_rotates_without_exposing_values(
    client: AsyncClient, db_engine, test_settings
) -> None:
    created = await client.post(
        "/api/v1/cameras", json=camera_payload(name="Rotating Camera")
    )
    camera_id = created.json()["id"]

    response = await client.patch(
        f"/api/v1/cameras/{camera_id}",
        json={"rtsp_username": "operator", "rtsp_password": "new-secret-value"},
    )

    assert response.status_code == 200
    assert "new-secret-value" not in response.text
    assert response.json()["has_rtsp_credentials"] is True

    stored = await _stored_camera(db_engine, camera_id)
    cipher = CredentialCipher(
        test_settings.credential_encryption_key.get_secret_value()
    )
    assert cipher.decrypt(stored.encrypted_credentials) == (
        "operator",
        "new-secret-value",
    )


async def test_invalid_request_does_not_echo_password(client: AsyncClient) -> None:
    payload = camera_payload(
        name="",
        rtsp_username="operator",
        rtsp_password=SECRET,
    )

    response = await client.post("/api/v1/cameras", json=payload)

    assert response.status_code == 422
    assert SECRET not in response.text
    assert "operator" not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        camera_payload(
            name="Conflicting Credentials",
            rtsp_main_url=f"rtsp://u:{SECRET}@cameras.example.test/main",
            rtsp_username="operator",
            rtsp_password=SECRET,
        ),
        camera_payload(
            name="Partial URL Credentials",
            rtsp_main_url="rtsp://operator@cameras.example.test/main",
        ),
    ],
)
async def test_conflicting_or_incomplete_credentials_are_rejected(
    client: AsyncClient, payload: dict
) -> None:
    response = await client.post("/api/v1/cameras", json=payload)

    assert response.status_code == 422
    assert response.json()["code"] in {"invalid_request", "invalid_camera_data"}
    assert SECRET not in response.text
