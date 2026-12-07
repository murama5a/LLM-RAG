from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from langfuse import get_client

from src.api.v1.dto.error import ErrorResponse
from src.api.v1.dto.evaluation import EvalRequest, EvalResponse
from src.api.v1.mapping.evaluation import build_metrics
from src.core.dependencies import (
    get_evaluation_buffer_service,
    get_rag_pipeline,
)
from src.core.exceptions import ServiceError
from src.core.settings import settings
from src.pipelines.rag.service import RagPipeline
from src.services.evaluation_buffer.service import EvaluationBufferService
from src.utils.formatter import format_datetime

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
async def run_eval(
    body: EvalRequest,
    rag_pipeline: RagPipeline = Depends(get_rag_pipeline),
    evaluation_buffer: EvaluationBufferService = Depends(
        get_evaluation_buffer_service
    ),
) -> EvalResponse:
    if rag_pipeline is None:
        raise ServiceError(
            503,
            "Rag pipeline is not ready",
            "RAG_PIPELINE_NOT_READY",
        )

    observer = get_client()

    evaluated_data = evaluation_buffer.get(body.request_id)

    evaluation_data = await rag_pipeline.run_evaluation(
        evaluated_data=evaluated_data,
        metrics=body.metrics,
    )

    for metric_name, score in evaluation_data.scores.items():
        observer.create_score(
            name=metric_name,
            value=float(score),
            trace_id=evaluation_data.trace_id,
            data_type="NUMERIC",
        )

    return EvalResponse(
        request_id=body.request_id,
        judge_model=settings.llm.evaluation.model,
        evaluated_at=format_datetime(datetime.now(timezone.utc)),
        metrics=build_metrics(scores=evaluation_data.scores)
    )
