"""FastAPI application wiring for the Umojee Vision Assistant."""

from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import get_app_settings, router
from app.config import PROJECT_ROOT, Settings, get_settings
from app.location import IpLocationResolver, build_location_resolver
from app.vision.engine import VisionEngine
from app.vision.errors import (
    ImageTooLargeError,
    InvalidContextError,
    InvalidImageError,
    InvalidQuestionError,
    ProviderAuthError,
    ProviderError,
    ProviderNotConfiguredError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UnsupportedImageError,
    VisionError,
)
from app.vision.factory import build_engine
from app.vision.models import HealthResponse

logger = logging.getLogger(__name__)
STATIC_DIR = PROJECT_ROOT / "static"

# Ordered from most specific to least specific.
_ERROR_STATUS: tuple[tuple[type[VisionError], int], ...] = (
    (InvalidQuestionError, 400),
    (InvalidContextError, 400),
    (InvalidImageError, 400),
    (UnsupportedImageError, 415),
    (ImageTooLargeError, 413),
    (ProviderNotConfiguredError, 503),
    (ProviderTimeoutError, 504),
    (ProviderRateLimitError, 429),
    (ProviderAuthError, 502),
    (ProviderUnavailableError, 502),
    (ProviderResponseError, 502),
    (ProviderError, 502),
)


def _status_for(error: VisionError) -> int:
    for error_type, status in _ERROR_STATUS:
        if isinstance(error, error_type):
            return status
    return 400


async def _vision_error_handler(_request: Request, exc: VisionError) -> JSONResponse:
    return JSONResponse(
        status_code=_status_for(exc),
        content={
            "status": "error",
            "code": exc.code,
            "message": str(exc),
        },
    )


async def _validation_error_handler(
    _request: Request, _exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "code": "invalid_request",
            "message": "The request is malformed or missing required fields.",
        },
    )


async def _unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled application error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "code": "internal_error",
            "message": "An unexpected error occurred while processing the request.",
        },
    )


async def _http_error_handler(
    _request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "code": "http_error",
            "message": str(exc.detail),
        },
    )


def create_app(
    settings: Settings | None = None,
    engine: VisionEngine | None = None,
    location_resolver: IpLocationResolver | None = None,
) -> FastAPI:
    """Create the application.

    ``engine`` is injectable so tests (and future interfaces) can supply a
    different VisionEngine without changing the routes.
    """
    resolved_settings = settings or get_settings()
    resolved_engine = engine or build_engine(resolved_settings)
    resolved_location_resolver = location_resolver or build_location_resolver(
        resolved_settings
    )

    app = FastAPI(
        title="Umojee Vision Assistant",
        description="Ask a question about a photograph using a cloud vision model.",
        version="0.1.0",
    )
    app.state.settings = resolved_settings
    app.state.engine = resolved_engine
    app.state.location_resolver = resolved_location_resolver

    app.add_exception_handler(VisionError, _vision_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_error_handler)
    app.add_exception_handler(Exception, _unhandled_error_handler)

    app.include_router(router)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(settings_dep: Settings = Depends(get_app_settings)) -> HealthResponse:
        """Report application liveness without making a paid provider call."""
        return HealthResponse(
            provider=settings_dep.vision_provider,
            model=settings_dep.vision_model,
            model_configured=settings_dep.model_configured,
        )

    # Mount the static web interface last so API and health routes win.
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="web")
    return app


app = create_app()
