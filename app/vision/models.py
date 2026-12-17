"""Pydantic models for vision inputs, outputs and health."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ImageMetadata(BaseModel):
    format: str = Field(description="Validated image format: JPEG, PNG or WEBP.")
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    size_bytes: int = Field(ge=1, description="Size of the normalized image bytes.")
    original_format: str | None = None
    original_width: int | None = None
    original_height: int | None = None
    original_size_bytes: int | None = None
    resized: bool = False
    orientation_corrected: bool = False


class VisionResult(BaseModel):
    status: Literal["success"] = "success"
    answer: str
    model: str
    latency_ms: int = Field(ge=0)
    context_used: str | None = None
    image: ImageMetadata


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "umojee-vision-lab"
    version: str = "0.1.0"
    provider: str = "deepseek"
    model: str
    model_configured: bool


class ErrorResponse(BaseModel):
    status: Literal["error"] = "error"
    code: str
    message: str
