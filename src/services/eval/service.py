from datetime import datetime, timezone

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from ragas import SingleTurnSample

from src.core.exceptions import (
    BadRequestError, 
    NotFoundError, 
    ServiceError,
)
from src.core.settings import settings
from src.evaluation.evaluator import evaluate_answer
from src.services.eval.schemas import EvalMetrics, EvalResponse


class EvalService:
    def __init__(
        self, 
        eval_llm: ChatOllama, 
        eval_embeddings: HuggingFaceEmbeddings,
    ):
        self.eval_llm = eval_llm
        self.eval_embeddings = eval_embeddings

    def run_evaluation(
        self,
        request_id: str,
        eval_buffer: dict[str, dict],
    ) -> tuple[EvalResponse, str]:
        evaluated_data = (
            eval_buffer.get(request_id) if eval_buffer else None
        )
            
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

            trace_id = evaluated_data.get("trace_id")
            if not trace_id:
                raise BadRequestError(
                    detail="trace_id is missing in eval buffer",
                    code="TRACE_ID_MISSING",
                )
        
            eval_data.append(SingleTurnSample(
                user_input=evaluated_data["question"],
                response=evaluated_data["answer"],
                retrieved_contexts=evaluated_data["contexts"],
                reference=evaluated_data["reference"],
            ))

            try:
                scores = evaluate_answer(
                    self.eval_llm, 
                    self.eval_embeddings, 
                    eval_data
                )
            except ConnectionError:
                raise ServiceError(
                    status_code=503,
                    detail="Evaluation LLM provider is unavailable, " \
                    "try again later",
                    code="OLLAMA_UNAVAILABLE",
                )

            response = EvalResponse(
                request_id=request_id,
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

            return response, trace_id