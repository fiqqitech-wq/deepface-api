"""Face detection and verify endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
import base64
from fastapi import APIRouter, Depends, Form

from ...config import Settings, get_settings
from ...logging import logger
from ...schemas import StreamResponse, ErrorResponse
from ...services import (
    stream_face,
)

router = APIRouter()


_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Invalid upload"},
    413: {"model": ErrorResponse, "description": "Payload too large"},
    500: {"model": ErrorResponse, "description": "Internal server error"},
}


@router.post(
    "/stream",
    response_model=StreamResponse,
    summary="Face stream find attributes",
    responses=_ERROR_RESPONSES,
)
async def stream(
    content: str = Form(...),
    settings: Settings = Depends(get_settings),
) -> StreamResponse:
    encoded_data = content.split(',')[1]
    nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)    
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    img_path = str(settings.output_dir / f"img_{timestamp}.jpg")
    db_path = str(settings.db_dir)
    cv2.imwrite(img_path, img)

    logger.info(
        "finding stream face img_path=%s db_path=%s",
        img_path,
        db_path,
        )

    dfs = await stream_face(
            img_path, db_path
        )

    faces: list[dict[str, Any]] = []
    for df in dfs:
        if len(df["identity"]) > 0:
            face_info: dict[str, Any] = {
                "identity": str(df["identity"][0]),
                "distance": float(df["distance"][0]),
                "confidence": float(df["confidence"][0]),
                "threshold": float(df["threshold"][0]),
                "hash": str(df["hash"][0]),
                "target_x": int(df["target_x"][0]),
                "target_y": int(df["target_x"][0]),
                "target_w": int(df["target_w"][0]),
                "target_h": int(df["target_h"][0]),
                "source_x": int(df["source_x"][0]),
                "source_y": int(df["source_y"][0]),
                "source_w": int(df["source_w"][0]),
                "source_h": int(df["source_h"][0]),
            }
            faces.append(face_info)
    

    return StreamResponse(
        status="success",
        dfs=faces,
    )