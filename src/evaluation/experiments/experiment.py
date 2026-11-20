import logging
from typing import Any

from langchain_ollama import ChatOllama
from langfuse import Evaluation, get_client
from langfuse._client.datasets import DatasetClient
from langfuse.api.commons.errors.not_found_error import (
    NotFoundError as LangfuseNotFoundError
)
from ragas.dataset_schema import SingleTurnSample

from src.core.settings import settings
from src.evaluation.testset.generator import load_reference_map
from src.services.rag.service import RagService

logger = logging.getLogger(__name__)


def get_or_create_dataset(
    dataset_name: str
) -> DatasetClient:
    observer = get_client()

    try:
        return observer.get_dataset(name=dataset_name)
    except LangfuseNotFoundError:
        pass

    reference_map = load_reference_map(path=dataset_name)

    observer.create_dataset(name=dataset_name)

    for question, reference in reference_map.items():
        observer.create_dataset_item(
            dataset_name=dataset_name,
            input=question,
            expected_output=reference,
        )

    return observer.get_dataset(dataset_name)


def make_ragas_evaluator(metric):
    async def evaluator(
        *,
        input,
        output,
        expected_output=None,
        **kwargs
    ) -> Evaluation:
        sample = SingleTurnSample(
            user_input=input,
            retrieved_contexts=output.get("contexts"),
            response=output.get("answer"),
            reference=expected_output,
        )

        metric_name = metric.name

        logger.info("[%s] starting evaluation", metric_name)

        try:
            score = await metric.single_turn_ascore(sample)

            logger.info("[%s] evaluation complete", metric_name)

            return Evaluation(name=metric.name, value=float(score))
        except Exception as e:
            logger.warning(
                "[%s] an error occured during evaluation: %s",
                metric_name,
                e
            )
            raise
    return evaluator


def make_rag_task(
    rag_service: RagService,
    prompt: str | None,
    reasoning: bool | None,
):
    def rag_task(*, item, **kwargs) -> dict[str, Any]:
        question = item.input

        rag_data = rag_service.run(
            question=question,
            top_k_retrieve=settings.retrieval.top_k_retrieve,
            top_k_final=settings.reranking.top_k_final,
            reasoning=reasoning,
            prompt=prompt,
        )

        return {
            "answer": rag_data.answer,
            "contexts": rag_data.contexts,
        }
    return rag_task
