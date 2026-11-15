import pytest
from unittest.mock import Mock

from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings

from src.core.exceptions import NotFoundError, BadRequestError, ServiceError
from src.services.eval.run.service import EvalService


def test_run_evaluation_eval_data_is_empty_raises_not_found():
    mock_service = EvalService(
        eval_llm=Mock(spec=ChatOllama),
        eval_embeddings=Mock(spec=HuggingFaceEmbeddings),
    )

    with pytest.raises(NotFoundError) as error:
        mock_service.run_evaluation(
            request_id="test_request_id",
            metrics=None,
            eval_buffer={}
        )

    assert error.value.status_code == 404
    assert error.value.detail == "Request with the provided ID not found"
    assert error.value.code == "REQUEST_ID_NOT_FOUND"


@pytest.mark.parametrize("reference", [None, ""])
def test_run_evaluation_reference_not_exists_raises_bad_request(reference):
    mock_service = EvalService(
        eval_llm=Mock(spec=ChatOllama),
        eval_embeddings=Mock(spec=HuggingFaceEmbeddings),
    )

    with pytest.raises(BadRequestError) as error:
        mock_service.run_evaluation(
            request_id="test_request_id",
            metrics=None,
            eval_buffer={"test_request_id": {"reference": reference}},
        )

    assert error.value.status_code == 400
    assert error.value.detail == (
        "No reference exists in the current testset, "
        "reference is required for evaluation"
    )
    assert error.value.code == "REFERENCE_REQUIRED"


def test_run_evaluation_ollama_is_unavailable_raises_service_error(mocker):
    mocker.patch(
        "src.services.eval.run.service.evaluate_answer",
        side_effect=ConnectionError()
    )

    mock_service = EvalService(
        eval_llm=Mock(spec=ChatOllama),
        eval_embeddings=Mock(spec=HuggingFaceEmbeddings),
    )

    with pytest.raises(ServiceError) as error:
        mock_service.run_evaluation(
            request_id="test_request_id",
            metrics=None,
            eval_buffer={
                "test_request_id": {
                    "trace_id": "trace_123",
                    "question": "question",
                    "answer": "answer",
                    "contexts": ["ctx_1", "ctx_2"],
                    "reference": "reference",
                }},
        )

    assert error.value.status_code == 503
    assert error.value.detail == (
        "Evaluation LLM provider is unavailable, try again later"
    )
    assert error.value.code == "OLLAMA_UNAVAILABLE"


def test_run_evaluation_success_returns_eval_data(mocker):
    mock_scores = {
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "llm_context_precision_with_reference": 0.7,
        "context_recall": 1.0,
    }

    mocker.patch(
        "src.services.eval.run.service.evaluate_answer",
        return_value=mock_scores
    )

    mock_service = EvalService(
        eval_llm=Mock(spec=ChatOllama),
        eval_embeddings=Mock(spec=HuggingFaceEmbeddings),
    )

    trace_id_in = "trace_123"

    eval_data = mock_service.run_evaluation(
        request_id="test_request_id",
        metrics=None,
        eval_buffer={
            "test_request_id": {
                "trace_id": trace_id_in,
                "question": "question",
                "answer": "answer",
                "contexts": ["ctx_1", "ctx_2"],
                "reference": "reference",
            }},
    )

    assert len(eval_data.scores) == len(mock_scores)

    for metric_name, score in eval_data.scores.items():
        assert metric_name in mock_scores.keys()
        assert score == mock_scores[metric_name]

    assert trace_id_in == eval_data.trace_id
