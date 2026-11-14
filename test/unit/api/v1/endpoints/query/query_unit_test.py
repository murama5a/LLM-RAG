from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from sentence_transformers import CrossEncoder

from src.core.dependencies import get_rag_service
from src.services.rag.schemas import QueryResponse, Source
from src.services.rag.service import RagService


def test_query_rag_service_is_not_ready_returns_503(unit_client):
    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: None

    response = unit_client.post(
        url="/api/v1/query",
        json={"question": "ping"},
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == (
        "RAG service is not ready: LLM/embeddings are unavailable"
    )
    assert data["code"] == "RAG_SERVICE_NOT_READY"


def test_query_prompt_not_found_returns_404(unit_client, mocker):
    prompt = "definitely_not_a_prompt_xyz.yaml"

    mock_service = RagService(
        reranker=Mock(spec=CrossEncoder),
        gen_llm=Mock(spec=ChatOllama),
        gen_embeddings=Mock(spec=OllamaEmbeddings),
    )
    mock_service._index = Mock()
    mock_service.reference_map = {"test": "answer"}

    mocker.patch(
        "src.services.rag.service.retrieve_top_k_results",
        return_value=[Document(page_content="chunk")],
    )
    mocker.patch(
        "src.services.rag.service.rerank_chunks",
        return_value=[Document(page_content="reranked_chunk")],
    )

    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: mock_service

    response = unit_client.post(
        url="/api/v1/query",
        json={
            "question": "test",
            "prompt": prompt,
        }
    )

    assert response.status_code == 404
    data = response.json()

    assert data["detail"] == f"Prompt not found: {prompt}"
    assert data["code"] == "PROMPT_NOT_FOUND"


def test_query_returns_200(unit_client):
    mock_service = Mock(spec=RagService)
    mock_service.reference_map = {"test": "answer"}

    mock_response = QueryResponse(
        request_id="test_requst_id",
        answer="answer",
        sources=[Source(
            document="doc",
            page_number=1,
            chunk_index=1,
            reranker_score=0.7,
            relative_score=0.8,
            chunk="chunk"
        )])

    mock_service.run.return_value = (
        mock_response,
        ["ctx1", "ctx2"]
    )

    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: mock_service

    response = unit_client.post(
        url="/api/v1/query",
        json={"question": "test"}
    )

    assert unit_client.app.state.eval_buffer["test_requst_id"]["reference"] == "answer"

    assert response.status_code == 200
    data = response.json()

    assert data["answer"] == "answer"
    assert len(data["sources"]) == 1
