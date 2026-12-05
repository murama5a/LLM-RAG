import pytest
from unittest.mock import Mock

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from ragas import SingleTurnSample

from src.core.exceptions import BadRequestError, ServiceError
from src.services.evaluation.service import EvaluationService
from src.services.model_registry.service import ModelRegistryService


def test_get_scores_returns_scores():
    metrics = [Mock()]

    metrics[0].name = "faithfulness"
    metrics[0].single_turn_score.return_value = 0.7

    eval_data = SingleTurnSample(
        user_input="question",
        response="answer",
        retrieved_contexts=["ctx1", "ctx2"],
        reference="answer",
    )

    service = EvaluationService(
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    scores = service._get_scores(eval_data=eval_data, metrics=metrics)

    assert scores == {"faithfulness": 0.7}


def test_evaluate_answer_ollama_is_unavailable_raises_service_error(mocker):
    metrics = ["context_recall", "answer_relevancy"]

    mock_llm = Mock(spec=ChatOllama)
    mock_llm.model = "model_name"

    mock_embeddings = Mock(spec=HuggingFaceEmbeddings)
    mock_embeddings.model_name = "model_name"

    eval_data = SingleTurnSample(
        user_input="question",
        response="answer",
        retrieved_contexts=["ctx1", "ctx2"],
        reference="answer",
    )

    mocker.patch(
        "src.services.evaluation.service.build_metrics",
        return_value=[Mock(), Mock()],
    )

    mocker.patch.object(
        EvaluationService,
        "_get_scores",
        side_effect=ConnectionError()
    )

    service = EvaluationService(
        model_registry_service=Mock(spec=ModelRegistryService)
    )
    with pytest.raises(ServiceError) as error:
        service._evaluate_answer(
            evaluator_llm=mock_llm,
            evaluator_embeddings=mock_embeddings,
            required_metrics=metrics,
            eval_data=eval_data,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "evaluation LLM provider is unavailable"
    assert error.value.code == "OLLAMA_UNAVAILABLE"


def test_evaluate_answer_scores_not_count_raises_service_error(mocker):
    metrics = ["context_recall", "answer_relevancy"]

    mock_llm = Mock(spec=ChatOllama)
    mock_llm.model = "model_name"

    mock_embeddings = Mock(spec=HuggingFaceEmbeddings)
    mock_embeddings.model_name = "model_name"

    eval_data = SingleTurnSample(
        user_input="question",
        response="answer",
        retrieved_contexts=["ctx1", "ctx2"],
        reference="answer",
    )

    mocker.patch(
        "src.services.evaluation.service.build_metrics",
        return_value=[Mock(), Mock()]
    )

    mocker.patch.object(
        EvaluationService,
        "_get_scores",
        side_effect=Exception()
    )

    service = EvaluationService(
        model_registry_service=Mock(spec=ModelRegistryService),
    )
    with pytest.raises(ServiceError) as error:
        service._evaluate_answer(
            evaluator_llm=mock_llm,
            evaluator_embeddings=mock_embeddings,
            required_metrics=metrics,
            eval_data=eval_data,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "an error occured while calculating scores"
    assert error.value.code == "SCORING_ERROR"


def test_evaluate_answer_returns_scores(mocker):
    metrics = ["context_recall", "answer_relevancy"]

    mock_llm = Mock(spec=ChatOllama)
    mock_llm.model = "model_name"

    mock_embeddings = Mock(spec=HuggingFaceEmbeddings)
    mock_embeddings.model_name = "model_name"

    eval_data = SingleTurnSample(
        user_input="question",
        response="answer",
        retrieved_contexts=["ctx1", "ctx2"],
        reference="answer",
    )

    mocked_scores = {
        "context_recall": 0.7,
        "answer_relevancy": 0.9,
    }

    mocker.patch(
        "src.services.evaluation.service.build_metrics",
        return_value=[Mock(), Mock()]
    )

    mock_get_scores = mocker.patch.object(
        EvaluationService,
        "_get_scores",
        return_value=mocked_scores
    )

    service = EvaluationService(
        model_registry_service=Mock(spec=ModelRegistryService)
    )

    scores = service._evaluate_answer(
        evaluator_llm=mock_llm,
        evaluator_embeddings=mock_embeddings,
        required_metrics=metrics,
        eval_data=eval_data,
    )

    assert scores == mocked_scores

    for score_name, score_value in scores.items():
        assert score_name in metrics
        assert isinstance(score_value, float)

    mock_get_scores.assert_called_once()
    call_args = mock_get_scores.call_args

    assert call_args.kwargs["eval_data"] == eval_data
    assert len(call_args.kwargs["metrics"]) == 2


def test_run_evaluation_llm_is_not_ready_raises_service_error():
    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.evaluation_llm = None

    service = EvaluationService(
        model_registry_service=model_registry_mock,
    )

    with pytest.raises(ServiceError) as error:
        service.run_evaluation(
            evaluated_data={
                "trace_id": "trace_123",
                "question": "question",
                "answer": "answer",
                "contexts": ["ctx_1", "ctx_2"],
                "reference": "reference",
            },
            metrics=None,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "evaluation LLM is unavailable"
    assert error.value.code == "EVALUATION_LLM_NOT_READY"


def test_run_evaluation_embeddings_are_not_ready_raises_service_error():
    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.evaluation_embeddings = None

    service = EvaluationService(
        model_registry_service=model_registry_mock,
    )

    with pytest.raises(ServiceError) as error:
        service.run_evaluation(
            evaluated_data={
                "trace_id": "trace_123",
                "question": "question",
                "answer": "answer",
                "contexts": ["ctx_1", "ctx_2"],
                "reference": "reference",
            },
            metrics=None,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "evaluation embeddings are unavailable"
    assert error.value.code == "EVALUATION_EMBEDDINGS_NOT_READY"


@pytest.mark.parametrize("reference", [None, ""])
def test_run_evaluation_reference_not_exists_raises_bad_request(reference):
    service = EvaluationService(
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(BadRequestError) as error:
        service.run_evaluation(
            evaluated_data={
                "trace_id": "trace_123",
                "reference": reference,
            },
            metrics=None,
        )

    assert error.value.status_code == 400
    assert error.value.detail == (
        "no reference exists in the current testset, "
        "reference is required for evaluation"
    )
    assert error.value.code == "REFERENCE_REQUIRED"


@pytest.mark.parametrize("trace_id", [None, ""])
def test_run_evaluation_trace_id_not_exists_raises_bad_request(trace_id):
    service = EvaluationService(
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(BadRequestError) as error:
        service.run_evaluation(
            evaluated_data={
                "trace_id": trace_id,
                "reference": "reference",
            },
            metrics=None,
        )

    assert error.value.status_code == 400
    assert error.value.detail == "trace_id is missing in eval buffer"
    assert error.value.code == "TRACE_ID_MISSING"


def test_run_evaluation_success_returns_eval_data(mocker):
    mock_scores = {
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "llm_context_precision_with_reference": 0.7,
        "context_recall": 1.0,
    }

    mocker.patch.object(
        EvaluationService,
        "_evaluate_answer",
        return_value=mock_scores
    )

    service = EvaluationService(
        model_registry_service=Mock(spec=ModelRegistryService)
    )

    trace_id_in = "trace_123"

    eval_data = service.run_evaluation(
        evaluated_data={
            "trace_id": trace_id_in,
            "question": "question",
            "answer": "answer",
            "contexts": ["ctx_1", "ctx_2"],
            "reference": "reference",
        },
        metrics=None,
    )

    assert len(eval_data.scores) == len(mock_scores)

    for metric_name, score in eval_data.scores.items():
        assert metric_name in mock_scores.keys()
        assert score == mock_scores[metric_name]

    assert eval_data.trace_id == trace_id_in
