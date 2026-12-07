import pytest
from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.core.exceptions import NotFoundError
from src.core.settings import settings
from src.pipelines.rag.schemas import RagData
from src.pipelines.rag.service import RagPipeline
from src.services.generator.service import GeneratorService
from src.services.evaluation.service import EvaluationService
from src.services.model_registry.service import ModelRegistryService
from src.services.retrieval.service import RetrievalService
from src.services.vectorstore.service import VectorstoreService


@pytest.mark.parametrize(
    "prompt",
    ["definitely_existing_prompt.csv", None],
    ids=[
        "prompt_is_not_none",
        "prompt_is_none",
    ]
)
def test_run_returns_rag_data(mocker, prompt):
    default_prompt = "test_active_prompt"
    mocker.patch.object(settings, "active_prompt", default_prompt)

    docs = [Document(page_content="reranked_chunk")]

    retrieval_mocker = mocker.patch.object(
        RetrievalService,
        "retrieve_top_k_reranked_chunks",
        return_value=docs
    )

    mock_message = Mock(spec=AIMessage)
    mock_message.id = "test_request_id"
    mock_message.content = "answer"

    generator_mocker = mocker.patch.object(
        GeneratorService,
        "generate_answer",
        return_value=mock_message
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
        prompt=prompt,
        reasoning=False,
    )

    retrieval_mocker.assert_called_once_with(
        query="question",
        k_retrieved=50,
        top_k_reranked=5,
    )

    generator_mocker.assert_called_once_with(
        query="question",
        reranked_docs=docs,
        prompt=prompt or default_prompt,
        reasoning=False,
    )

    assert isinstance(rag_data, RagData)

    assert rag_data.request_id == mock_message.id
    assert rag_data.answer == mock_message.content
    assert rag_data.contexts == [doc.page_content for doc in docs]
    assert rag_data.docs == docs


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
