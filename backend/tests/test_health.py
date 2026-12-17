"""Health, startup and database connectivity tests."""

from __future__ import annotations

from httpx import AsyncClient

from backend.app.core.database import check_database_connection


async def test_application_startup_registers_required_routes(app) -> None:
    paths = app.openapi()["paths"]
    assert "/api/v1/health" in paths
    assert "/api/v1/health/database" in paths
    assert "/api/v1/cameras" in paths
    assert "/api/v1/cameras/{camera_id}" in paths


async def test_liveness_endpoint(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "Bahir Dar Traffic Intelligence & Enforcement API"
    assert body["version"] == "0.1.0"


async def test_database_connectivity_helper(db_engine) -> None:
    await check_database_connection(db_engine)


async def test_database_health_endpoint(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health/database")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["latency_ms"] >= 0


async def test_unknown_route_has_consistent_error_format(client: AsyncClient) -> None:
    response = await client.get("/api/v1/not-a-real-route")

    assert response.status_code == 404
    body = response.json()
    assert body["status"] == "error"
    assert body["code"] == "http_error"
    assert isinstance(body["message"], str)
