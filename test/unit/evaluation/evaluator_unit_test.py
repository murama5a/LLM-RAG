import pytest
from unittest.mock import Mock

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from ragas import SingleTurnSample
from ragas.embeddings.base import LangchainEmbeddingsWrapper
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics.base import MetricWithEmbeddings, MetricWithLLM

from src.core.exceptions import BadRequestError
from src.evaluation.evaluator import (
    evaluate_answer,
    get_metrics,
    get_scores,
    RAGAS_METRICS,
)


@pytest.mark.parametrize(
    "metrics, metrics_count",
    [
        (["llm_context_recall", "faithfulness"], 2),
        (["response_relevancy", "response_relevancy"], 1),
        (None, len(RAGAS_METRICS))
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

    result = get_metrics(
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
        get_metrics(
            eval_llm=mock_llm,
            eval_embeddings=mock_embeddings,
            requested_metrics=invalid_metrics,
        )

    assert error.value.status_code == 400
    assert error.value.code == "METRICS_NOT_RECOGNIZED"

    for metric in invalid_metrics:
        assert metric in error.value.detail


def test_get_scores_returns_scores():
    metrics = [Mock()]

    metrics[0].name = "faithfulness"
    metrics[0].single_turn_score.return_value = 0.7

    eval_data = SingleTurnSample(
        user_input="question",
        response="answer",
        retrieved_contexts=["ctx1", "ctx2"],
        reference="answer"
    )

    scores = get_scores(eval_data=eval_data, metrics=metrics)

    assert scores == {"faithfulness": 0.7}


def test_evaluate_answer_returns_scores(mocker):
    metrics = ["llm_context_recall", "response_relevancy"]

    mock_llm = Mock(spec=ChatOllama)
    mock_llm.model = "model_name"

    mock_embeddings = Mock(spec=HuggingFaceEmbeddings)
    mock_embeddings.model_name = "model_name"

    eval_data = SingleTurnSample(
        user_input="question",
        response="answer",
        retrieved_contexts=["ctx1", "ctx2"],
        reference="answer"
    )

    mock_get_scores = mocker.patch(
        "src.evaluation.evaluator.get_scores",
        return_value={
            "llm_context_recall": 0.7,
            "response_relevancy": 0.9,
        },
    )

    scores = evaluate_answer(
        evaluator_llm=mock_llm,
        evaluator_embeddings=mock_embeddings,
        required_metrics=metrics,
        eval_data=eval_data,
    )

    assert len(scores) > 0

    for score_name, score_value in scores.items():
        assert score_name in RAGAS_METRICS.keys()
        assert isinstance(score_value, float)

    mock_get_scores.assert_called_once()
    call_args = mock_get_scores.call_args

    assert call_args.kwargs["eval_data"] == eval_data
    assert len(call_args.kwargs["metrics"]) == 2
