from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from ragas import RunConfig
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


def build_metrics(
    eval_llm: ChatOllama,
    eval_embeddings: HuggingFaceEmbeddings,
    requested_metrics: list[str] | None = None,
) -> list:
    available_metrics = {
        "faithfulness": Faithfulness,
        "llm_context_precision_with_reference": (
            LLMContextPrecisionWithReference
        ),
        "context_recall": LLMContextRecall,
        "answer_relevancy": ResponseRelevancy,
    }

    if requested_metrics is not None:
        unknown = set(requested_metrics) - set(available_metrics)

        if unknown:
            raise BadRequestError(
                detail=f"Metrics not recognized: {unknown}",
                code="METRICS_NOT_RECOGNIZED",
            )

        metrics_list = [
            available_metrics[k]for k in dict.fromkeys(requested_metrics)
        ]
    else:
        metrics_list = list(available_metrics.values())

    metrics = []
    run_config = RunConfig()

    for metric_class in metrics_list:
        metric = metric_class()

        if isinstance(metric, MetricWithLLM):
            metric.llm = LangchainLLMWrapper(eval_llm)
        if isinstance(metric, MetricWithEmbeddings):
            metric.embeddings = LangchainEmbeddingsWrapper(eval_embeddings)

        metric.init(run_config)
        metrics.append(metric)

    return metrics
