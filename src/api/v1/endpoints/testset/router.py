from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from src.api.v1.dto.testset import (
    TestsetGenerateRequest,
    TestsetGenerateResponse,
)
from src.api.v1.dto.error import ErrorResponse
from src.core.dependencies import get_testset_service
from src.core.settings import settings
from src.core.exceptions import ServiceError
from src.models.embeddings import create_gen_embeddings
from src.services.testset.service import TestsetService
from src.utils.formatting import format_datetime

router = APIRouter(prefix="/testset", tags=["testset"])


@router.post(
    "/generate",
    responses={
        200: {"model": TestsetGenerateResponse},
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }
)
def rebuild_index(
    body: TestsetGenerateRequest,
    testset_service: TestsetService = Depends(get_testset_service)
):
    if testset_service is None:
        raise ServiceError(
            503,
            "Testset service is not ready: LLM/embeddings are unavailable",
            "TESTSET_SERVICE_NOT_READY",
        )

    embeddings = (
        create_gen_embeddings(batch_size=body.batch_size)
        if body.batch_size is not None
        else None
    )

    path = body.testset_name or settings.active_testset

    testset_service.generate_testset(
        path=path,
        chunks_range=body.chunks_range,
        testset_size=body.testset_size,
        gen_embeddings=embeddings,
    )

    return TestsetGenerateResponse(
        status="created",
        created_at=format_datetime(datetime.now(timezone.utc)),
    )
