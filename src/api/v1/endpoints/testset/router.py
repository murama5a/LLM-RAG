from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from src.api.v1.dto.error import ErrorResponse
from src.api.v1.dto.testset import (
    TestsetGenerateRequest,
    TestsetGenerateResponse,
)
from src.core.dependencies import get_testset_service
from src.services.testset.service import TestsetService
from src.utils.formatter import format_datetime

router = APIRouter(prefix="/testset", tags=["testset"])


@router.post(
    "/generate",
    responses={
        200: {"model": TestsetGenerateResponse},
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }
)
def generate_testset(
    body: TestsetGenerateRequest,
    testset_service: TestsetService = Depends(get_testset_service)
):
    testset_service.generate_reference_map(
        path=body.testset_name,
        chunks_range=body.chunks_range,
        testset_size=body.testset_size,
    )

    return TestsetGenerateResponse(
        status="created",
        created_at=format_datetime(datetime.now(timezone.utc)),
        testset_name=body.testset_name,
    )
