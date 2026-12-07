import inspect
import logging
from typing import Any

from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from src.core.exceptions import BadRequestError

logger = logging.getLogger(__name__)


def build_metrics(
    eval_llm: InstructorBaseRagasLLM,
    eval_embeddings: BaseRagasEmbedding,
    requested_metrics: list[str] | None = None,
) -> list:
    available_metrics = {
        "faithfulness": Faithfulness,
        "context_precision": ContextPrecision,
        "context_recall": ContextRecall,
        "answer_relevancy": AnswerRelevancy,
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

    for metric_class in metrics_list:
        if metric_class is AnswerRelevancy:
            metric = metric_class(llm=eval_llm, embeddings=eval_embeddings)
        else:
            metric = metric_class(llm=eval_llm)

        metrics.append(metric)

    return metrics


async def get_score(
    metric: Any,
    params: dict[str, Any]
) -> float:
    valid_params = inspect.signature(metric.ascore).parameters

    filtered_kwargs = {
        k: v
        for k, v
        in params.items()
        if k in valid_params
    }

    score = await metric.ascore(**filtered_kwargs)
    return float(score.value)
