import pytest
import re
from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.core.enums import ChunkRelevancyIndex
from src.core.exceptions import NotFoundError
from src.core.settings import settings
from src.pipelines.rag.schemas import RagData
from src.pipelines.rag.service import RagPipeline
from src.services.generator.schemas import GenerationData
from src.services.generator.service import GeneratorService
from src.services.evaluation.service import EvaluationService
from src.services.model_registry.service import ModelRegistryService
from src.services.retrieval.schemas import RetrievalData
from src.services.retrieval.service import RetrievalService
from src.services.vectorstore.service import VectorstoreService


@pytest.mark.parametrize(
    "reranker_score, chunk_relevancy_index",
    [
        (0.999, ChunkRelevancyIndex.HIGH),
        (0.3, ChunkRelevancyIndex.MEDIUM),
    ],
    ids=[
        "high_reranker_score",
        "low_reranker_score_high_relative_score",
    ]
)
def test_run_returns_rag_data_context_relevancy_is_not_low(
    reranker_score,
    chunk_relevancy_index,
    mocker,
):
    default_prompt = "test_active_prompt"
    mocker.patch.object(settings, "active_prompt", default_prompt)

    retrieval_data = RetrievalData(
        docs=[
            Document(
                page_content="reranked_chunk",
                metadata={
                    "reranker_score": reranker_score,
                    "relative_score": 0.999,
                }
            )
        ],
        retrieval_ms=10,
        reranking_ms=20,
        total_ms=30,
    )

    retrieval_mocker = mocker.patch.object(
        RetrievalService,
        "retrieve_top_k_reranked_chunks",
        return_value=retrieval_data
    )

    mock_message = Mock(spec=AIMessage)
    mock_message.id = "test_request_id"
    mock_message.content = "answer"

    generation_data = GenerationData(
        response=mock_message,
        prompt_ms=2,
        generation_ms=10,
        total_ms=12,
    )

    generator_mocker = mocker.patch.object(
        GeneratorService,
        "generate_answer",
        return_value=generation_data
    )

    model_registry_mock = Mock(spec=ModelRegistryService)

    generator_service = GeneratorService(
        model_registry_service=model_registry_mock,
    )

    retrieval_service = RetrievalService(
        vectorstore_service=Mock(spec=VectorstoreService),
        model_registry_service=model_registry_mock,
    )

    service = RagPipeline(
        retrieval_service=retrieval_service,
        generator_service=generator_service,
        evaluation_service=Mock(spec=EvaluationService),
    )

    rag_data = service.run(
        question="question",
        top_k_retrieve=50,
        top_k_final=5,
        prompt=None,
        reasoning=False,
    )

    retrieval_mocker.assert_called_once_with(
        query="question",
        k_retrieved=50,
        top_k_reranked=5,
    )

    generator_mocker.assert_called_once_with(
        query="question",
        reranked_docs=retrieval_data.docs,
        prompt=default_prompt,
        reasoning=False,
    )

    assert isinstance(rag_data, RagData)

    assert rag_data.request_id == mock_message.id
    assert rag_data.answer == mock_message.content
    assert rag_data.contexts == [
        doc.page_content for doc in retrieval_data.docs
    ]
    assert rag_data.docs == retrieval_data.docs

    assert rag_data.timings.retrieval_ms == retrieval_data.retrieval_ms
    assert rag_data.timings.reranking_ms == retrieval_data.reranking_ms

    assert rag_data.timings.prompt_ms == generation_data.prompt_ms
    assert rag_data.timings.generation_ms == generation_data.generation_ms

    assert rag_data.timings.total_ms == (
        retrieval_data.total_ms + generation_data.total_ms
    )

    assert rag_data.chunk_relevancy == chunk_relevancy_index


def test_run_returns_rag_data_context_relevancy_is_low(mocker):
    default_prompt = "test_active_prompt"
    mocker.patch.object(settings, "active_prompt", default_prompt)

    retrieval_data = RetrievalData(
        docs=[
            Document(
                page_content="reranked_chunk",
                metadata={
                    "reranker_score": 0.09,
                    "relative_score": 0.2,
                }
            )
        ],
        retrieval_ms=10,
        reranking_ms=20,
        total_ms=30,
    )

    retrieval_mocker = mocker.patch.object(
        RetrievalService,
        "retrieve_top_k_reranked_chunks",
        return_value=retrieval_data
    )

    model_registry_mock = Mock(spec=ModelRegistryService)

    generator_service = GeneratorService(
        model_registry_service=model_registry_mock,
    )

    retrieval_service = RetrievalService(
        vectorstore_service=Mock(spec=VectorstoreService),
        model_registry_service=model_registry_mock,
    )

    service = RagPipeline(
        retrieval_service=retrieval_service,
        generator_service=generator_service,
        evaluation_service=Mock(spec=EvaluationService),
    )

    rag_data = service.run(
        question="question",
        top_k_retrieve=50,
        top_k_final=5,
        prompt=None,
        reasoning=False,
    )

    retrieval_mocker.assert_called_once_with(
        query="question",
        k_retrieved=50,
        top_k_reranked=5,
    )

    assert isinstance(rag_data, RagData)

    assert re.fullmatch(
        r"^lc_run--[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}-0$",
        rag_data.request_id
    ) is not None

    assert rag_data.answer == "В контексте нет ответа."
    assert rag_data.contexts == [
        doc.page_content for doc in retrieval_data.docs
    ]
    assert rag_data.docs == retrieval_data.docs

    assert rag_data.timings.retrieval_ms == retrieval_data.retrieval_ms
    assert rag_data.timings.reranking_ms == retrieval_data.reranking_ms

    assert rag_data.timings.prompt_ms == 0
    assert rag_data.timings.generation_ms == 0
    assert rag_data.timings.total_ms == retrieval_data.total_ms

    assert rag_data.chunk_relevancy == ChunkRelevancyIndex.LOW


@pytest.mark.asyncio
async def test_run_evaluation_no_evaluated_data_raises_not_found_error():
    evaluation_mock = Mock(spec=EvaluationService)

    service = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    with pytest.raises(NotFoundError) as error:
        await service.run_evaluation(
            evaluated_data=None,
            metrics=["context_recall"],
        )

    assert error.value.status_code == 404
    assert error.value.detail == "request with the provided ID not found"
    assert error.value.code == "REQUEST_ID_NOT_FOUND"

    evaluation_mock.run_evaluation.assert_not_called()
