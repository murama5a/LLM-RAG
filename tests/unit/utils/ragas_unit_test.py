import pytest
from unittest.mock import AsyncMock, Mock

from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from src.core.exceptions import BadRequestError
from src.utils.ragas import build_metrics, get_score

RAGAS_METRICS = {
    "faithfulness": Faithfulness,
    "context_precision": ContextPrecision,
    "context_recall": ContextRecall,
    "answer_relevancy": AnswerRelevancy,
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
    mock_llm = Mock(spec=InstructorBaseRagasLLM)
    mock_embeddings = Mock(spec=BaseRagasEmbedding)

    result = build_metrics(
        eval_llm=mock_llm,
        eval_embeddings=mock_embeddings,
        requested_metrics=metrics,
    )

    assert len(result) == metrics_count

    for metric in result:
        assert type(metric) in RAGAS_METRICS.values()

        assert metric.llm is mock_llm

        if isinstance(metric, AnswerRelevancy):
            assert metric.embeddings is mock_embeddings


def test_get_metrics_invalid_metrics_data_returns_400():
    invalid_metrics = ["faitfulnesss", "llm_context_recoll"]

    mock_llm = Mock(spec=InstructorBaseRagasLLM)
    mock_embeddings = Mock(spec=BaseRagasEmbedding)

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


@pytest.mark.asyncio
async def test_get_score_returns_score():
    metric = Mock()
    score = 0.7

    metric.ascore = AsyncMock(return_value=Mock(value=score))

    eval_data = {
        "user_input": "question",
        "response": "answer",
        "retrieved_contexts": ["ctx1", "ctx2"],
        "reference": "answer",
    }

    result = await get_score(metric=metric, params=eval_data)

    assert result == score


@pytest.mark.asyncio
async def test_get_score_filters_extra_params():
    class FakeMetric:
        name = "faithfulness"

        async def ascore(self, user_input: str, response: str) -> Mock:
            return Mock(value=0.7)

    metric = FakeMetric()

    result = await get_score(
        metric=metric,
        params={
            "user_input": "question",
            "response": "answer",
            "retrieved_contexts": ["ctx1", "ctx2"],
            "reference": "reference",
        }
    )

    assert result == 0.7
