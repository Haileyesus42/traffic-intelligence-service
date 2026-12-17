"""HTTP routes for the Vision Assistant API."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app.config import Settings
from app.location import IpLocationResolver
from app.vision.engine import MAX_CONTEXT_LENGTH, VisionEngine
from app.vision.errors import (
    ImageTooLargeError,
    InvalidImageError,
    InvalidQuestionError,
)
from app.vision.models import VisionResult

router = APIRouter(prefix="/api/v1/vision", tags=["vision"])

MAX_DEVICE_METADATA_CHARS = 250


def get_vision_engine(request: Request) -> VisionEngine:
    """Dependency injection hook; tests can override or supply their own engine."""
    return request.app.state.engine


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_location_resolver(request: Request) -> IpLocationResolver | None:
    return request.app.state.location_resolver


def _client_ip(request: Request, *, trust_proxy_headers: bool) -> str | None:
    """Return the client address, optionally honouring X-Forwarded-For.

    Only enable TRUST_PROXY_HEADERS behind a proxy that overwrites the header;
    otherwise a client could spoof its own location hint.
    """
    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            first = forwarded.split(",", 1)[0].strip()
            if first:
                return first
    return request.client.host if request.client else None


@router.post(
    "/analyze",
    response_model=VisionResult,
    summary="Analyze an image with a natural-language question",
)
def analyze(
    request: Request,
    image: UploadFile | None = File(default=None, description="JPEG, PNG or WebP image"),
    question: str | None = Form(default=None, description="Question about the image"),
    context: str | None = Form(
        default=None,
        description="Optional explicit location/context override (e.g. future GPS)",
    ),
    device_metadata: str | None = Form(
        default=None,
        description="Optional wearable device metadata text",
    ),
    engine: VisionEngine = Depends(get_vision_engine),
    settings: Settings = Depends(get_app_settings),
    location_resolver: IpLocationResolver | None = Depends(get_location_resolver),
) -> VisionResult:
    """Validate the upload, then run the shared VisionEngine."""
    if image is None:
        raise InvalidImageError("An image file is required.")
    if question is None or not question.strip():
        raise InvalidQuestionError("Please provide a question about the image.")

    # Reject before reading when the parser already knows the size.
    if image.size is not None and image.size > settings.max_image_bytes:
        raise ImageTooLargeError(
            f"Image exceeds the {settings.max_image_bytes} byte upload limit."
        )

    try:
        raw = image.file.read(settings.max_image_bytes + 1)
    finally:
        image.file.close()

    if len(raw) > settings.max_image_bytes:
        raise ImageTooLargeError(
            f"Image exceeds the {settings.max_image_bytes} byte upload limit."
        )
    if not raw:
        raise InvalidImageError("The uploaded image is empty.")

    # An explicit context (for example precise GPS from a phone app) wins.
    # Otherwise infer a coarse location from the connection's IP address.
    resolved_context = context.strip() if isinstance(context, str) and context.strip() else None
    if resolved_context is None and settings.ip_location_enabled and location_resolver is not None:
        resolved_context = location_resolver.resolve_for_client(
            _client_ip(request, trust_proxy_headers=settings.trust_proxy_headers),
            allow_server_fallback=settings.ip_location_fallback_to_server,
        )

    metadata_text = (
        device_metadata.strip()
        if isinstance(device_metadata, str) and device_metadata.strip()
        else None
    )
    if metadata_text:
        metadata_text = metadata_text[:MAX_DEVICE_METADATA_CHARS]
        if resolved_context:
            remaining = MAX_CONTEXT_LENGTH - len(resolved_context) - 2
            if remaining > 0:
                resolved_context = (
                    resolved_context + "\n\n" + metadata_text[:remaining]
                )
        else:
            resolved_context = metadata_text[:MAX_CONTEXT_LENGTH]

    return engine.analyze(raw, question, context=resolved_context)
