import logging

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langfuse import get_client, observe
from ragas import RunConfig, SingleTurnSample
from ragas.embeddings.base import LangchainEmbeddingsWrapper
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)
from ragas.metrics.base import MetricWithEmbeddings, MetricWithLLM

from src.core.exceptions import BadRequestError

logger = logging.getLogger(__name__)

RAGAS_METRICS = {
    "faithfulness": Faithfulness,
    "llm_context_precision_with_reference": (
        LLMContextPrecisionWithReference
    ),
    "llm_context_recall": LLMContextRecall,
    "response_relevancy": ResponseRelevancy,
}


def get_metrics(
    eval_llm: ChatOllama,
    eval_embeddings: HuggingFaceEmbeddings,
    requested_metrics: list[str] | None = None,
) -> list:
    if requested_metrics is not None:
        unknown = set(requested_metrics) - set(RAGAS_METRICS)

        if unknown:
            raise BadRequestError(
                detail=f"Metrics not recognized: {unknown}",
                code="METRICS_NOT_RECOGNIZED",
            )

        metrics_list = [
            RAGAS_METRICS[k]for k in dict.fromkeys(requested_metrics)
        ]
    else:
        metrics_list = list(RAGAS_METRICS.values())

    metrics = []

    for metric_class in metrics_list:
        metric = metric_class()

        if isinstance(metric, MetricWithLLM):
            metric.llm = LangchainLLMWrapper(eval_llm)
        if isinstance(metric, MetricWithEmbeddings):
            metric.embeddings = LangchainEmbeddingsWrapper(eval_embeddings)

        metric.init(RunConfig())
        metrics.append(metric)

    return metrics


def get_scores(
    eval_data: SingleTurnSample,
    metrics: list
) -> dict[str, float]:
    scores = {}

    for metric in metrics:
        metric_name = metric.name

        logger.info("[%s] starting evaluation", metric_name)

        try:
            score = metric.single_turn_score(eval_data)
            logger.info("[%s] evaluation complete", metric_name)
        except Exception as e:
            logger.warning(
                "[%s] an error occured during evaluation: %s",
                metric_name,
                e
            )
            continue

        scores[metric_name] = score

    return scores


@observe(
    as_type="evaluator",
    capture_input=False,
    capture_output=False,
)
def evaluate_answer(
    evaluator_llm: ChatOllama,
    evaluator_embeddings: HuggingFaceEmbeddings,
    required_metrics: list[str] | None,
    eval_data: SingleTurnSample,
) -> dict[str, float]:
    input_data = {
        "judge": evaluator_llm.model,
        "embeddings": evaluator_embeddings.model_name,
        "question": eval_data.user_input,
        "answer": eval_data.response,
        "reference": eval_data.reference,
    }

    observer = get_client()
    observer.update_current_span(input=input_data)

    metrics = get_metrics(
        evaluator_llm,
        evaluator_embeddings,
        required_metrics,
    )

    scores = get_scores(eval_data=eval_data, metrics=metrics)

    observer.update_current_span(output=scores)

    return scores
