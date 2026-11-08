from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from langfuse import get_client

from src.api.v1.endpoints.schemas import ErrorResponse
from src.api.v1.endpoints.eval.schemas import (
    EvalMetrics, 
    EvalRequest, 
    EvalResponse,
)
from src.core.dependencies import get_eval_buffer, get_eval_service
from src.core.exceptions import ServiceError
from src.core.settings import settings
from src.services.eval_service import EvalService

router = APIRouter(prefix="/eval", tags=["eval"])

metric_names = [
    "faithfulness",
    "answer_relevancy",
    "llm_context_precision_with_reference",
    "context_recall",
]


@router.post(
    "/run",
    responses={
        200: {"model": EvalResponse},
        404: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }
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

    scores, evaluated_data = eval_service.run_evaluation(
        body.request_id, 
        eval_buffer
    )

    for metric_name in metric_names:
        if metric_name in scores:
            value = scores[metric_name]
                    
            observer.create_score(
                name=metric_name,
                value=float(value.item()),
                trace_id=evaluated_data["trace_id"],
                data_type="NUMERIC",
            )

    return EvalResponse(
        request_id=body.request_id,
        judge_model=settings.eval.model,
        evaluated_at=(
            datetime
            .now(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        ),
        metrics=EvalMetrics(
            faithfulness=scores["faithfulness"].item(),
            answer_relevancy=scores["answer_relevancy"].item(),
            llm_context_precision_with_reference=
                scores["llm_context_precision_with_reference"].item(),
            context_recall=scores["context_recall"].item(),
        )
    ) 
