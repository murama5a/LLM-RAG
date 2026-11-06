from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langfuse import get_client
from ragas import SingleTurnSample

from src.api.v1.endpoints.schemas import ErrorResponse
from src.api.v1.endpoints.eval.schemas import (
    EvalMetrics, 
    EvalRequest, 
    EvalResponse,
)
from src.core.dependencies import (
    get_eval_buffer, 
    get_eval_embeddings, 
    get_eval_llm,
)
from src.core.exceptions import (
    BadRequestError, 
    NotFoundError, 
    ServiceError,
)
from src.core.settings import settings
from src.rag.evaluation import evaluate_answer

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
    eval_llm: ChatOllama = Depends(get_eval_llm), 
    eval_embeddings: HuggingFaceEmbeddings = Depends(get_eval_embeddings),
    eval_buffer: dict[str, dict] = Depends(get_eval_buffer),
) -> EvalResponse:
    if eval_llm is None:
        raise ServiceError(
            503, 
            "Evaluation LLM is unavailable", 
            "EVAL_LLM_UNAVAILABLE",
        )

    if eval_embeddings is None:
        raise ServiceError(
            503, 
            "Evaluation embeddings are unavailable", 
            "EVAL_EMBEDDINGS_UNAVAILABLE",
        )

    observer = get_client()

    evaluated_data = eval_buffer.get(body.request_id) if eval_buffer else None
    
    if evaluated_data is None:
        raise NotFoundError(
            detail="Request with the provided ID not found",
            code="REQUEST_ID_NOT_FOUND",
        )
    else:
        eval_data: list[SingleTurnSample] = []

        if not evaluated_data["reference"]:
            raise BadRequestError(
                detail="No reference exists in the current testset, " \
                "reference is required for evaluation",
                code="REFERENCE_REQUIRED",
            )

        eval_data.append(SingleTurnSample(
            user_input=evaluated_data["question"],
            response=evaluated_data["response"],
            retrieved_contexts=evaluated_data["contexts"],
            reference=evaluated_data["reference"],
        ))

        try:
            scores = evaluate_answer(eval_llm, eval_embeddings, eval_data)
        except ConnectionError:
            raise ServiceError(
                status_code=503,
                detail="Evaluation LLM provider is unavailable, try again later",
                code="OLLAMA_UNAVAILABLE",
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
