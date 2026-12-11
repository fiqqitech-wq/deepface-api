"""Aggregated v1 router."""

from __future__ import annotations

from fastapi import APIRouter

from . import analyze, health, verify, find, stream

router = APIRouter()
router.include_router(health.router, tags=["health"])
router.include_router(analyze.router, tags=["analyze"])
router.include_router(verify.router, tags=["verify"])
router.include_router(find.router, tags=["find"])
router.include_router(stream.router, tags=["stream"])
