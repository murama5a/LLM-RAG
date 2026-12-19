import asyncio
from datetime import datetime, timezone

import structlog
from fastapi import APIRouter
from langfuse import get_client

from src.api.v1.dto.error import ErrorResponse
from src.api.v1.dto.evaluation import EvalRequest, EvalResponse
from src.api.v1.mapping.evaluation import build_metrics
from src.core.dependencies import (
    EvaluationBufferServiceDep,
    RagPipelineDep,
)
from src.core.exceptions import ServiceError
from src.core.locks import operation_lock
from src.core.settings import settings
from src.utils.formatter import format_datetime

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/eval", tags=["eval"])


@router.post(
    "/run",
    responses={
        200: {"model": EvalResponse},
        404: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    response_model_exclude_none=True,
)
async def run_evaluation(
    body: EvalRequest,
    rag_pipeline: RagPipelineDep,
    evaluation_buffer: EvaluationBufferServiceDep,
) -> EvalResponse:
    if rag_pipeline is None:
        raise ServiceError(
            503,
            "Rag pipeline is not ready",
            "RAG_PIPELINE_NOT_READY",
        )

    try:
        observer = get_client()
    except ConnectionError as error:
        logger.warning(
            "langfuse.unavailable",
            outcome="failure",
            reason=type(error).__name__,
            detail=str(error),
        )

        observer = None

    query_request_id = body.request_id
    metrics = body.metrics

    evaluated_data = evaluation_buffer.get(query_request_id)

    logger.info(
        "evaluation.run_started",
        evaluated_request_id=query_request_id,
        metrics=metrics,
    )

    await asyncio.to_thread(operation_lock.acquire)

    try:
        evaluation_data = await rag_pipeline.run_evaluation(
            evaluated_data=evaluated_data,
            metrics=metrics,
        )
    finally:
        operation_lock.release()

    scores = evaluation_data.scores

    if observer is not None:
        for metric_name, score in scores.items():
            try:
                observer.create_score(
                    name=metric_name,
                    value=float(score),
                    trace_id=evaluation_data.trace_id,
                    data_type="NUMERIC",
                )
            except Exception as error:
                logger.warning(
                    "langfuse.create_score",
                    outcome="failure",
                    reason=type(error).__name__,
                    metric=metric_name,
                    exc_info=True,
                )

    logger.info(
        "evaluation.run_completed",
        scores=scores,
    )

    return EvalResponse(
        request_id=query_request_id,
        judge_model=settings.llm.evaluation.model,
        evaluated_at=format_datetime(datetime.now(timezone.utc)),
        metrics=build_metrics(scores=scores)
    )
