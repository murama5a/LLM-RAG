from unittest.mock import Mock

from src.core.dependencies import (
    get_evaluation_buffer_service,
    get_rag_pipeline,
)

from src.pipelines.rag.service import RagPipeline
from src.services.evaluation.schemas import EvaluationData
from src.services.evaluation.service import EvaluationService
from src.services.evaluation_buffer.service import EvaluationBufferService
from src.services.generator.service import GeneratorService
from src.services.retrieval.service import RetrievalService


def test_run_returns_200(unit_client, mocker):
    mock_scores = {
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "llm_context_precision_with_reference": 0.7,
        "context_recall": 1.0,
    }

    run_evaluation_mocker = mocker.patch.object(
        RagPipeline,
        "run_evaluation",
        return_value=EvaluationData(
            scores=mock_scores,
            trace_id="trace_123",
        )
    )

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=Mock(spec=EvaluationService),
    )

    evaluated_data = {
        "trace_id": "trace_123",
        "question": "test question",
        "answer": "test answer",
        "contexts": ["ctx1", "ctx2"],
        "reference": "test reference",
    }

    evaluation_buffer = EvaluationBufferService()
    evaluation_buffer.put(
        key="test_request_id",
        value=evaluated_data,
    )

    unit_client.app.dependency_overrides[
        get_rag_pipeline
    ] = lambda: pipeline

    unit_client.app.dependency_overrides[
        get_evaluation_buffer_service
    ] = lambda: evaluation_buffer

    metrics = ["context_recall"]

    response = unit_client.post(
        url="/api/v1/eval/run",
        json={
            "request_id": "test_request_id",
            "metrics": metrics
        },
    )

    run_evaluation_mocker.assert_called_once_with(
        metrics=metrics,
        evaluated_data=evaluated_data,
    )

    assert response.status_code == 200
    data = response.json()

    response_fields = {"request_id", "judge_model", "evaluated_at"}

    assert response_fields.issubset(data.keys())
    assert len(data["metrics"]) > 0

    for metric_name, score in data["metrics"].items():
        assert metric_name in mock_scores.keys()
        assert score == mock_scores[metric_name]


def test_run_rag_pipeline_is_not_ready_returns_503(unit_client):
    unit_client.app.dependency_overrides[
        get_evaluation_buffer_service
    ] = lambda: Mock(spec=EvaluationBufferService)

    unit_client.app.dependency_overrides[
        get_rag_pipeline
    ] = lambda: None

    response = unit_client.post(
        url="/api/v1/eval/run",
        json={"request_id": "test_request_id"},
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == "Rag pipeline is not ready"
    assert data["code"] == "RAG_PIPELINE_NOT_READY"
