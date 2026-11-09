from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from ragas import SingleTurnSample
from pandas import DataFrame

from src.core.exceptions import (
    BadRequestError, 
    NotFoundError, 
    ServiceError,
)
from src.evaluation.evaluator import evaluate_answer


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
    ) -> tuple[DataFrame, dict]:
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
        
            eval_data.append(SingleTurnSample(
                user_input=evaluated_data["question"],
                response=evaluated_data["response"],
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

            return scores, evaluated_data