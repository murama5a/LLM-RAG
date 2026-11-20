from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from langfuse import get_client

from src.api.v1.dto.error import ErrorResponse
from src.api.v1.dto.eval import EvalRequest, EvalResponse
from src.api.v1.mapping.eval import build_metrics
from src.core.dependencies import get_eval_buffer, get_eval_service
from src.core.exceptions import ServiceError
from src.core.settings import settings
from src.services.eval.run.service import EvalService
from src.utils.formatting import format_datetime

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
def run_eval(
    body: EvalRequest,
    eval_service: EvalService = Depends(get_eval_service),
    eval_buffer: dict[str, dict] = Depends(get_eval_buffer),
) -> EvalResponse:
    if eval_service is None:
        raise ServiceError(
            503,
            "Eval service is not ready: LLM/embeddings are unavailable",
            "EVAL_SERVICE_NOT_READY",
        )

    observer = get_client()

    eval_data = eval_service.run_evaluation(
        request_id=body.request_id,
        metrics=body.metrics,
        eval_buffer=eval_buffer,
    )

    for metric_name, score in eval_data.scores.items():
        observer.create_score(
            name=metric_name,
            value=float(score),
            trace_id=eval_data.trace_id,
            data_type="NUMERIC",
        )

    return EvalResponse(
        request_id=body.request_id,
        judge_model=settings.llm.evaluation.model,
        evaluated_at=format_datetime(datetime.now(timezone.utc)),
        metrics=build_metrics(scores=eval_data.scores)
    )
