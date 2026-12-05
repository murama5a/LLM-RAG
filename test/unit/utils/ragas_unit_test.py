import pytest
from unittest.mock import Mock

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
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
from src.utils.ragas import build_metrics

RAGAS_METRICS = {
    "faithfulness": Faithfulness,
    "llm_context_precision_with_reference": (
        LLMContextPrecisionWithReference
    ),
    "context_recall": LLMContextRecall,
    "answer_relevancy": ResponseRelevancy,
}


@pytest.mark.parametrize(
    "metrics, metrics_count",
    [
        (["context_recall", "faithfulness"], 2),
        (["answer_relevancy", "answer_relevancy"], 1),
        (None, len(RAGAS_METRICS)),
    ],
    ids=[
        "different_metric_names",
        "duplicating_metric_names",
        "no_exact_metrics_specified",
    ]
)
def test_get_metrics_returns_metrics(metrics, metrics_count):
    mock_llm = Mock(spec=ChatOllama)
    mock_embeddings = Mock(spec=HuggingFaceEmbeddings)

    result = build_metrics(
        eval_llm=mock_llm,
        eval_embeddings=mock_embeddings,
        requested_metrics=metrics,
    )

    assert len(result) == metrics_count

    for metric in result:
        assert type(metric) in RAGAS_METRICS.values()

        if isinstance(metric, MetricWithLLM):
            assert isinstance(metric.llm, LangchainLLMWrapper)
        if isinstance(metric, MetricWithEmbeddings):
            assert isinstance(metric.embeddings, LangchainEmbeddingsWrapper)


def test_get_metrics_invalid_metrics_data_returns_400():
    invalid_metrics = ["faitfulnesss", "llm_context_recoll"]

    mock_llm = Mock(spec=ChatOllama)
    mock_embeddings = Mock(spec=HuggingFaceEmbeddings)

    with pytest.raises(BadRequestError) as error:
        build_metrics(
            eval_llm=mock_llm,
            eval_embeddings=mock_embeddings,
            requested_metrics=invalid_metrics,
        )

    assert error.value.status_code == 400
    assert error.value.code == "METRICS_NOT_RECOGNIZED"

    for metric in invalid_metrics:
        assert metric in error.value.detail
