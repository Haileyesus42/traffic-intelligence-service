"""Liveness and database-health endpoints."""

from __future__ import annotations

import logging
from time import perf_counter

from fastapi import APIRouter, Request

from backend.app.core.database import check_database_connection
from backend.app.core.exceptions import DatabaseUnavailableError
from backend.app.schemas.health import DatabaseHealthResponse, HealthResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthResponse, summary="Application liveness")
async def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    return HealthResponse(service=settings.app_name, version=settings.app_version)


@router.get(
    "/database",
    response_model=DatabaseHealthResponse,
    summary="Database connectivity",
    description="Execute a lightweight SELECT 1 against PostgreSQL.",
)
async def database_health(request: Request) -> DatabaseHealthResponse:
    started = perf_counter()
    try:
        await check_database_connection(request.app.state.engine)
    except Exception as exc:
        logger.exception("Database health check failed")
        raise DatabaseUnavailableError() from exc
    return DatabaseHealthResponse(
        database="ok",
        latency_ms=round((perf_counter() - started) * 1000, 3),
    )
