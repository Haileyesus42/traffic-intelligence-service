"""FastAPI application factory for the Bahir Dar Traffic Intelligence & Enforcement backend."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.api import cameras, health
from backend.app.core.config import Settings, get_settings
from backend.app.core.database import (
    build_engine,
    build_session_factory,
    check_database_connection,
)
from backend.app.core.exceptions import AppError
from backend.app.core.security import CredentialCipher

logger = logging.getLogger(__name__)


def _error(
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, object]] | None = None,
) -> JSONResponse:
    body: dict[str, object] = {"status": "error", "code": code, "message": message}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status_code, content=body)


async def _app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    return _error(exc.status_code, exc.code, exc.message)


async def _validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    # Return field locations and messages but never the submitted input values:
    # a malformed request may contain an RTSP password.
    details: list[dict[str, object]] = []
    for error in exc.errors():
        location = [
            str(part)
            for part in error.get("loc", ())
            if part not in {"body", "query", "path"}
        ]
        details.append(
            {
                "field": ".".join(location) or "request",
                "message": error.get("msg", "Invalid value"),
            }
        )
    return _error(
        422,
        "invalid_request",
        "The request is malformed or contains invalid fields.",
        details,
    )


async def _http_error_handler(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    return _error(exc.status_code, "http_error", str(exc.detail))


async def _integrity_error_handler(
    _request: Request, _exc: IntegrityError
) -> JSONResponse:
    return _error(
        409,
        "conflict",
        "The camera conflicts with existing data.",
    )


async def _database_error_handler(_request: Request, exc: SQLAlchemyError) -> JSONResponse:
    logger.exception("Database operation failed", exc_info=exc)
    return _error(503, "database_unavailable", "The database is unavailable.")


async def _unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled application error", exc_info=exc)
    return _error(500, "internal_error", "An unexpected error occurred while processing the request.")


def create_app(
    settings: Settings | None = None,
    engine: AsyncEngine | None = None,
) -> FastAPI:
    """Create the application with optional dependency injection for tests."""
    resolved_settings = settings or get_settings()
    resolved_engine = engine or build_engine(resolved_settings)
    session_factory = build_session_factory(resolved_engine)
    cipher = CredentialCipher(resolved_settings.credential_encryption_key.get_secret_value())

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if resolved_settings.database_check_on_startup:
            try:
                await check_database_connection(resolved_engine)
            except Exception:
                # Keep liveness available so /api/v1/health/database can report
                # the outage, while logging the startup failure for operators.
                logger.exception("Database connectivity check failed at startup")
        yield
        await resolved_engine.dispose()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Production camera registry foundation for Bahir Dar Traffic Intelligence & Enforcement. "
            "Stage 1 exposes camera metadata operations and database health only."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.engine = resolved_engine
    app.state.session_factory = session_factory
    app.state.credential_cipher = cipher

    app.add_exception_handler(AppError, _app_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_error_handler)
    app.add_exception_handler(IntegrityError, _integrity_error_handler)
    app.add_exception_handler(SQLAlchemyError, _database_error_handler)
    app.add_exception_handler(Exception, _unhandled_error_handler)

    if resolved_settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(resolved_settings.cors_origin_list),
            allow_credentials=False,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "Authorization"],
        )

    app.include_router(health.router, prefix=resolved_settings.api_v1_prefix)
    app.include_router(cameras.router, prefix=resolved_settings.api_v1_prefix)
    return app


app = create_app()
