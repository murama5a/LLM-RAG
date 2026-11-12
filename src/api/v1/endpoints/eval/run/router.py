from fastapi import APIRouter, Depends
from langfuse import get_client

from src.api.v1.dto.error import ErrorResponse
from src.api.v1.dto.eval import EvalRequest
from src.core.dependencies import get_eval_buffer, get_eval_service
from src.core.exceptions import ServiceError
from src.services.eval.run.schemas import EvalResponse
from src.services.eval.run.service import EvalService

router = APIRouter(prefix="/eval", tags=["eval"])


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

    response, trace_id = eval_service.run_evaluation(
        request_id=body.request_id,
        metrics=body.metrics, 
        eval_buffer=eval_buffer,
    )

    for metric_name, score in response.metrics.model_dump().items():
        observer.create_score(
            name=metric_name,
            value=float(score),
            trace_id=trace_id,
            data_type="NUMERIC",
        )

    return response
