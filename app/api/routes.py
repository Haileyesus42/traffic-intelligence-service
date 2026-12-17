"""HTTP routes for the Vision Assistant API."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app.config import Settings
from app.vision.engine import VisionEngine
from app.vision.errors import (
    ImageTooLargeError,
    InvalidImageError,
    InvalidQuestionError,
)
from app.vision.models import VisionResult

router = APIRouter(prefix="/api/v1/vision", tags=["vision"])


def get_vision_engine(request: Request) -> VisionEngine:
    """Dependency injection hook; tests can override or supply their own engine."""
    return request.app.state.engine


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


@router.post(
    "/analyze",
    response_model=VisionResult,
    summary="Analyze an image with a natural-language question",
)
def analyze(
    image: UploadFile | None = File(default=None, description="JPEG, PNG or WebP image"),
    question: str | None = Form(default=None, description="Question about the image"),
    context: str | None = Form(
        default=None,
        description="Optional grounding such as a location or event description",
    ),
    engine: VisionEngine = Depends(get_vision_engine),
    settings: Settings = Depends(get_app_settings),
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

    return engine.analyze(raw, question, context=context)
