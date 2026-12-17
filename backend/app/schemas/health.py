"""Health-check response contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str
    version: str


class DatabaseHealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    database: str
    latency_ms: float = Field(ge=0)
