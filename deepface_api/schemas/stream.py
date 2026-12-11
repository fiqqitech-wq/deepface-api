"""Schemas for face stream find endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class StreamDFS(BaseModel):
    identity: str | None = None
    distance: float | None = None
    confidence: float | None = None
    threshold: float | None = None
    hash: str | None = None
    target_x: int | None = None
    target_y: int | None = None
    target_w: int | None = None
    target_h: int | None = None
    source_x: int | None = None
    source_y: int | None = None
    source_w: int | None = None
    source_h: int | None = None


class StreamResponse(BaseModel):
    status: str = Field(default="success")
    dfs: list[StreamDFS]
    