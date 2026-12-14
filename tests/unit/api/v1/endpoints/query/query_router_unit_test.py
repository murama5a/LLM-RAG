from unittest.mock import Mock

from langchain_core.documents import Document

from src.api.v1.dto.query import Source, TimingBreakdown
from src.core.dependencies import (
    get_evaluation_buffer_service,
    get_rag_pipeline,
    get_testset_service,
)
from src.core.enums import ChunkRelevancyIndex
from src.pipelines.rag.schemas import RagData
from src.pipelines.rag.service import RagPipeline
from src.services.generator.service import GeneratorService
from src.services.evaluation.service import EvaluationService
from src.services.evaluation_buffer.service import EvaluationBufferService
from src.services.retrieval.service import RetrievalService
from src.services.testset.service import TestsetService


def test_query_rag_service_is_not_ready_returns_503(unit_client):
    unit_client.app.dependency_overrides[
        get_rag_pipeline
    ] = lambda: None

    unit_client.app.dependency_overrides[
        get_testset_service
    ] = lambda: Mock(spec=TestsetService)

    unit_client.app.dependency_overrides[
        get_evaluation_buffer_service
    ] = lambda: Mock(spec=EvaluationBufferService)

    response = unit_client.post(
        url="/api/v1/query",
        json={"question": "ping"},
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == "Rag pipeline is not ready"
    assert data["code"] == "RAG_PIPELINE_NOT_READY"


def test_query_returns_200(unit_client, mocker):
    timings = TimingBreakdown(
        retrieval_ms=10,
        reranking_ms=20,
        prompt_ms=2,
        generation_ms=100,
        total_ms=132,
    )
    chunk_relevancy = ChunkRelevancyIndex.HIGH

    rag_data = RagData(
        request_id="test_request_id",
        answer="answer",
        contexts=["ctx1", "ctx2"],
        docs=[Mock(spec=Document)],
        timings=timings,
        chunk_relevancy=chunk_relevancy,
    )

    mocker.patch.object(
        RagPipeline,
        "run",
        return_value=rag_data
    )

    testset_service_mock = Mock(spec=TestsetService)
    testset_service_mock.reference_map = {"test": "ref_value"}

    evaluation_buffer = EvaluationBufferService()

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=Mock(spec=EvaluationService),
    )

    sources = [
        Source(
            document="doc",
            page_number="1",
            chunk_index=1,
            reranker_score=0.7,
            relative_score=0.8,
            chunk="chunk",
        )]

    build_sources_mocker = mocker.patch(
        "src.api.v1.endpoints.query.router.build_sources",
        return_value=sources
    )

    trace_id = "trace_123"

    mock_client = Mock()
    mock_client.get_current_trace_id.return_value = trace_id

    mocker.patch(
        "src.api.v1.endpoints.query.router.get_client",
        return_value=mock_client
    )

    unit_client.app.dependency_overrides[
        get_rag_pipeline
    ] = lambda: pipeline

    unit_client.app.dependency_overrides[
        get_testset_service
    ] = lambda: testset_service_mock

    unit_client.app.dependency_overrides[
        get_evaluation_buffer_service
    ] = lambda: evaluation_buffer

    question = "test"

    response = unit_client.post(
        url="/api/v1/query",
        json={"question": question},
    )

    build_sources_mocker.assert_called_once_with(rag_data.docs)

    buffered_data = evaluation_buffer.get("test_request_id")

    assert buffered_data["trace_id"] == trace_id
    assert buffered_data["question"] == question
    assert buffered_data["answer"] == rag_data.answer
    assert buffered_data["contexts"] == rag_data.contexts
    assert buffered_data["reference"] == (
        testset_service_mock.reference_map.get(question)
    )

    assert response.status_code == 200
    data = response.json()

    assert "generated_at" in data.keys()
    assert data["answer"] == rag_data.answer
    assert len(data["sources"]) == len(sources)
    assert data["timings"] == timings.model_dump()
    assert data["chunk_relevancy"] == chunk_relevancy
