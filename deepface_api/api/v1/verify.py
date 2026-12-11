"""Face detection and verify endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, UploadFile

from ...config import Settings, get_settings
from ...logging import logger
from ...schemas import VerifyResponse, ErrorResponse
from ...services import (
    verify_face,
)

router = APIRouter()


_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Invalid upload"},
    413: {"model": ErrorResponse, "description": "Payload too large"},
    500: {"model": ErrorResponse, "description": "Internal server error"},
}


@router.post(
    "/verify",
    response_model=VerifyResponse,
    summary="Face verify attributes",
    responses=_ERROR_RESPONSES,
)
async def verify(
    file1: UploadFile = File(..., description="Image file (jpg/png/webp/...)."),
    file2: UploadFile = File(..., description="Image file (jpg/png/webp/...)."),
    settings: Settings = Depends(get_settings),
) -> VerifyResponse:
    contents1 = await file1.read()
    contents2 = await file2.read()
    nparr1 = np.frombuffer(contents1, np.uint8)
    nparr2 = np.frombuffer(contents2, np.uint8)
    img1 = cv2.imdecode(nparr1, cv2.IMREAD_COLOR)
    img2 = cv2.imdecode(nparr2, cv2.IMREAD_COLOR)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    img_path1 = str(settings.output_dir / f"img1_{timestamp}.jpg")
    img_path2 = str(settings.output_dir / f"img2_{timestamp}.jpg")
    cv2.imwrite(img_path1, img1)
    cv2.imwrite(img_path2, img2)

    logger.info(
        "verify face img_path1=%s img_path2=%s",
        img_path1,
        img_path2,
        )

    verifi = await verify_face(
            img_path1, img_path2
        )
    

    return VerifyResponse(
        status="success",
        verified=verifi["verified"],
        distance=verifi["distance"],
        threshold=verifi["threshold"],
        confidence=verifi["confidence"],
        model=verifi["model"],
        detector_backend=verifi["detector_backend"],
        similarity_metric=verifi["similarity_metric"],
    )