"""Schemas for face verify endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field

class VerifyResponse(BaseModel):
    status: str = Field(default="success")
    verified: bool = Field(default=False)
    distance: float | None = Field(default=None)
    threshold: float | None = Field(default=None)
    confidence: float | None = Field(default=None)
    model: str | None = None
    detector_backend: str | None = None
    similarity_metric: str | None = None