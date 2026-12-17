"""Camera registry API tests."""

from __future__ import annotations

from uuid import uuid4

from httpx import AsyncClient

from backend.tests.helpers import camera_payload


async def register(client: AsyncClient, **overrides) -> dict:
    response = await client.post("/api/v1/cameras", json=camera_payload(**overrides))
    assert response.status_code == 201, response.text
    return response.json()


async def test_register_camera_returns_sanitized_metadata(client: AsyncClient) -> None:
    response = await client.post("/api/v1/cameras", json=camera_payload())

    assert response.status_code == 201
    assert response.headers["location"] == f"/api/v1/cameras/{response.json()['id']}"
    camera = response.json()
    assert camera["name"] == "North Gate Main"
    assert camera["junction"] == "Bealegziaber Junction"
    assert camera["status"] == "active"
    assert camera["rtsp_main_url"] == "rtsp://cameras.example.test:554/main"
    assert camera["has_rtsp_credentials"] is False
    assert camera["created_at"]
    assert camera["updated_at"]


async def test_list_cameras_returns_items_and_pagination_metadata(client: AsyncClient) -> None:
    for index in range(3):
        await register(client, name=f"Camera {index}")

    response = await client.get("/api/v1/cameras", params={"page": 1, "page_size": 2})

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert body["page"] == 1
    assert body["page_size"] == 2
    assert body["total_pages"] == 2
    assert len(body["items"]) == 2
    assert body["items"][0]["name"] == "Camera 2"


async def test_get_camera(client: AsyncClient) -> None:
    created = await register(client)

    response = await client.get(f"/api/v1/cameras/{created['id']}")

    assert response.status_code == 200
    assert response.json()["id"] == created["id"]
    assert response.json()["name"] == "North Gate Main"


async def test_update_camera_and_clear_optional_fields(client: AsyncClient) -> None:
    created = await register(client)

    response = await client.patch(
        f"/api/v1/cameras/{created['id']}",
        json={
            "name": "North Gate Renamed",
            "description": None,
            "status": "maintenance",
            "manufacturer": None,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "North Gate Renamed"
    assert body["description"] is None
    assert body["status"] == "maintenance"
    assert body["manufacturer"] is None


async def test_deactivate_camera_is_soft_delete(client: AsyncClient) -> None:
    created = await register(client)

    response = await client.delete(f"/api/v1/cameras/{created['id']}")

    assert response.status_code == 200
    assert response.json()["status"] == "inactive"

    fetched = await client.get(f"/api/v1/cameras/{created['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "inactive"

    inactive = await client.get("/api/v1/cameras", params={"status": "inactive"})
    assert inactive.status_code == 200
    assert {item["id"] for item in inactive.json()["items"]} == {created["id"]}


async def test_reactivate_camera(client: AsyncClient) -> None:
    created = await register(client)
    await client.delete(f"/api/v1/cameras/{created['id']}")

    response = await client.patch(
        f"/api/v1/cameras/{created['id']}", json={"status": "active"}
    )

    assert response.status_code == 200
    assert response.json()["status"] == "active"


async def test_duplicate_camera_name_is_rejected(client: AsyncClient) -> None:
    await register(client, name="Unique Camera")

    duplicate = await client.post(
        "/api/v1/cameras", json=camera_payload(name="Unique Camera")
    )

    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "duplicate_camera"

    duplicate_case = await client.post(
        "/api/v1/cameras", json=camera_payload(name="unique camera")
    )
    assert duplicate_case.status_code == 409


async def test_missing_camera_returns_404(client: AsyncClient) -> None:
    camera_id = str(uuid4())
    responses = [
        await client.get(f"/api/v1/cameras/{camera_id}"),
        await client.patch(f"/api/v1/cameras/{camera_id}", json={}),
        await client.delete(f"/api/v1/cameras/{camera_id}"),
    ]
    for response in responses:
        assert response.status_code == 404, response.text
        assert response.json()["code"] == "camera_not_found"


async def test_invalid_camera_data_is_rejected(client: AsyncClient) -> None:
    bad_payloads = [
        camera_payload(name=""),
        camera_payload(rtsp_main_url="http://cameras.example.test/main"),
        camera_payload(latitude=91),
        camera_payload(longitude=-181),
        camera_payload(status="broken"),
        camera_payload(rtsp_username="operator"),
        camera_payload(frame_rate=0),
    ]

    for payload in bad_payloads:
        response = await client.post("/api/v1/cameras", json=payload)
        assert response.status_code == 422, response.text
        body = response.json()
        assert body["status"] == "error"
        assert body["code"] == "invalid_request"
        assert body["details"]

    null_required = await client.patch(
        f"/api/v1/cameras/{uuid4()}", json={"name": None}
    )
    assert null_required.status_code == 422


async def test_list_filters_and_search(client: AsyncClient) -> None:
    await register(client, name="North One", junction="North Junction", status="active")
    await register(client, name="North Two", junction="North Junction", status="active")
    await register(client, name="North Three", junction="North Junction", status="maintenance")
    await register(client, name="South One", junction="South Junction", status="active")
    await register(client, name="South Two", junction="South Junction", status="inactive")
    await register(client, name="East One", junction="East Junction", status="offline")

    by_status = await client.get("/api/v1/cameras", params={"status": "active"})
    assert by_status.status_code == 200
    assert by_status.json()["total"] == 3

    by_junction = await client.get(
        "/api/v1/cameras", params={"junction": "South Junction"}
    )
    assert by_junction.status_code == 200
    assert by_junction.json()["total"] == 2

    by_search = await client.get("/api/v1/cameras", params={"search": "NORTH"})
    assert by_search.status_code == 200
    assert by_search.json()["total"] == 3

    combined = await client.get(
        "/api/v1/cameras",
        params={"status": "active", "junction": "North Junction", "search": "one"},
    )
    assert combined.status_code == 200
    assert combined.json()["total"] == 1
    assert combined.json()["items"][0]["name"] == "North One"


async def test_pagination_bounds_are_validated(client: AsyncClient) -> None:
    for page in (0,):
        response = await client.get("/api/v1/cameras", params={"page": page})
        assert response.status_code == 422
    response = await client.get("/api/v1/cameras", params={"page_size": 101})
    assert response.status_code == 422


async def test_patch_duplicate_name_is_rejected(client: AsyncClient) -> None:
    first = await register(client, name="First Camera")
    second = await register(client, name="Second Camera")

    response = await client.patch(
        f"/api/v1/cameras/{second['id']}", json={"name": first["name"]}
    )

    assert response.status_code == 409
    assert response.json()["code"] == "duplicate_camera"
