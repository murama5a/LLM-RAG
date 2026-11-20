import pytest
from unittest.mock import Mock

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder

from src.core.exceptions import BadRequestError, ServiceError
from src.services.rag.service import RagService


def test_prepare_index_sources_not_found_raises_bad_request(mocker):
    mocker.patch(
        "src.services.rag.service.index_exists",
        return_value=False,
    )
    mocker.patch("src.services.rag.service.get_sources", return_value=[])

    mock_service = RagService(
        reranker=Mock(spec=CrossEncoder),
        gen_llm=Mock(spec=ChatOllama),
        gen_embeddings=Mock(spec=CacheBackedEmbeddings),
    )

    with pytest.raises(BadRequestError) as error:
        mock_service.prepare_index(
            chunk_size=1000,
            chunk_overlap=200,
            force_rebuild=True,
        )

    assert error.value.status_code == 400
    assert error.value.detail == (
        "An error occured while trying to build index: "
        "no supported sources found"
    )
    assert error.value.code == "NO_SOURCES_FOUND"


def test_run_index_not_exists_raises_service_error():
    mock_service = RagService(
        reranker=Mock(spec=CrossEncoder),
        gen_llm=Mock(spec=ChatOllama),
        gen_embeddings=Mock(spec=CacheBackedEmbeddings),
    )
    mock_service._index = None

    with pytest.raises(ServiceError) as error:
        mock_service.run(
            question="question",
            top_k_retrieve=50,
            top_k_final=5,
        )

    assert error.value.status_code == 503
    assert error.value.detail == (
        "Index not exists, add sources (if not any) and rebuild the index"
    )
    assert error.value.code == "INDEX_NOT_READY"


def test_run_ollama_is_unavailable_raises_service_error(mocker):
    mocker.patch(
        "src.services.rag.service.retrieve_top_k_results",
        return_value=[Document(page_content="chunk")],
    )
    mocker.patch(
        "src.services.rag.service.rerank_chunks",
        return_value=[Document(page_content="reranked_chunk")],
    )
    mocker.patch(
        "src.services.rag.service.generate_answer",
        side_effect=ServiceError(
            status_code=503,
            detail="Ollama is unavailable",
            code="OLLAMA_UNAVAILABLE",
        )
    )

    mock_service = RagService(
        reranker=Mock(spec=CrossEncoder),
        gen_llm=Mock(spec=ChatOllama),
        gen_embeddings=Mock(spec=CacheBackedEmbeddings),
    )

    mocker.patch.object(mock_service, "_index", return_value=Mock())

    with pytest.raises(ServiceError) as error:
        mock_service.run(
            question="question",
            top_k_retrieve=50,
            top_k_final=5,
        )

    assert error.value.status_code == 503


@pytest.mark.parametrize(
    ("prompt", "gen_llm"),
    [
        ("definitely_existing_prompt.csv", Mock(spec=ChatOllama)),
        ("definitely_existing_prompt.csv", None),
        (None, Mock(spec=ChatOllama)),
        (None, None),
    ],
    ids=[
        "prompt_gen_llm",
        "prompt_no_gen_llm",
        "no_prompt_gen_llm",
        "no_prompt_no_gen_llm",
    ]
)
def test_run_returns_rag_data(mocker, prompt, gen_llm):
    mocker.patch(
        "src.services.rag.service.retrieve_top_k_results",
        return_value=[Document(page_content="chunk")],
    )

    docs = [Document(page_content="reranked_chunk")]

    mocker.patch(
        "src.services.rag.service.rerank_chunks",
        return_value=docs,
    )

    mock_message = Mock(spec=AIMessage)
    mock_message.id = "test_request_id"
    mock_message.content = "answer"

    mocker.patch(
        "src.services.rag.service.generate_answer",
        return_value=mock_message,
    )

    mock_service = RagService(
        reranker=Mock(spec=CrossEncoder),
        gen_llm=Mock(spec=ChatOllama),
        gen_embeddings=Mock(spec=CacheBackedEmbeddings),
    )

    mocker.patch.object(mock_service, "_index", return_value=Mock())

    spy_run = mocker.spy(mock_service, "run")

    rag_data = mock_service.run(
        question="question",
        top_k_retrieve=50,
        top_k_final=5,
        gen_llm=gen_llm,
        prompt=prompt,
    )

    assert spy_run.call_args.kwargs["gen_llm"] is gen_llm
    assert spy_run.call_args.kwargs["prompt"] == prompt

    assert rag_data.request_id == mock_message.id
    assert rag_data.answer == mock_message.content
    assert rag_data.contexts == [doc.page_content for doc in docs]
    assert rag_data.docs == docs
