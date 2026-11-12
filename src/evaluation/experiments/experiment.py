import logging
from typing import Any

from langfuse import Evaluation, get_client
from langfuse._client.datasets import DatasetClient
from langfuse.api import NotFoundError as LangfuseNotFoundError
from ragas.dataset_schema import SingleTurnSample

from src.core.exceptions import NotFoundError
from src.core.paths import paths
from src.core.settings import settings
from src.evaluation.testset.generator import load_existing_testset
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

    testset_path = paths.data.test_data / dataset_name
    testset = load_existing_testset(path=testset_path)

    if testset is None:
        raise NotFoundError(
            detail=(
                f"Unable to create dataset, "
                f"testset not found: {dataset_name}"),
            code="TESTSET_NOT_FOUND"
        )
    
    reference_map = zip(testset["user_input"], testset["reference"])
    
    observer.create_dataset(name=dataset_name)
                    
    for question, reference in reference_map:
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

def make_rag_task(rag_service: RagService, prompt: str | None):
    def rag_task(*, item, **kwargs) -> dict[str, Any]:
        question = item.input

        response, contexts = rag_service.run(
            question=question, 
            top_k_retrieve=settings.retrieval.top_k_retrieve, 
            top_k_final=settings.reranking.top_k_final,
            prompt=prompt,
        )

        return {
            "answer": response.answer,
            "contexts": contexts,
        }
    return rag_task
