from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from ragas import SingleTurnSample

from src.core.exceptions import (
    BadRequestError,
    NotFoundError,
    ServiceError,
)
from src.evaluation.evaluator import evaluate_answer
from src.services.eval.run.schemas import EvalData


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
        metrics: list[str] | None,
        eval_buffer: dict[str, dict],
    ) -> EvalData:
        evaluated_data = (
            eval_buffer.get(request_id) if eval_buffer else None
        )

        if evaluated_data is None:
            raise NotFoundError(
                detail="Request with the provided ID not found",
                code="REQUEST_ID_NOT_FOUND",
            )
        else:
            if not evaluated_data["reference"]:
                raise BadRequestError(
                    detail="No reference exists in the current testset, "
                    "reference is required for evaluation",
                    code="REFERENCE_REQUIRED",
                )

            trace_id = evaluated_data.get("trace_id")

            if not trace_id:
                raise BadRequestError(
                    detail="trace_id is missing in eval buffer",
                    code="TRACE_ID_MISSING",
                )

            eval_data = SingleTurnSample(
                user_input=evaluated_data["question"],
                response=evaluated_data["answer"],
                retrieved_contexts=evaluated_data["contexts"],
                reference=evaluated_data["reference"],
            )

            try:
                scores = evaluate_answer(
                    evaluator_llm=self.eval_llm,
                    evaluator_embeddings=self.eval_embeddings,
                    required_metrics=metrics,
                    eval_data=eval_data
                )
            except ConnectionError:
                raise ServiceError(
                    status_code=503,
                    detail="Evaluation LLM provider is unavailable, "
                    "try again later",
                    code="OLLAMA_UNAVAILABLE",
                )

            return EvalData(
                scores=scores,
                trace_id=trace_id,
            )
