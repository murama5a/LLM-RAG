from unittest.mock import Mock

from langchain_core.documents import Document

from src.core.dependencies import get_rag_service
from src.services.rag_service import RagService


def test_query_rag_service_is_not_ready_returns_503(unit_client):
    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: None

    response = unit_client.post(
        "/api/v1/query", 
        json={"question": "ping"},
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == (
        "RAG service is not ready: LLM/embeddings are unavailable"
    )
    assert data["code"] == "RAG_SERVICE_NOT_READY"
       
def test_query_index_returns_200(unit_client):
    mock_service = Mock(spec=RagService)
    mock_service.reference_map = {}
    mock_service.run.return_value = (
        [Document(
            page_content="",
            metadata={
                "chunk_index": 1,
                "reranker_score": 0.7,
                "relative_score": 1.0,
                "source": "test.pdf",
                "page_label": "1",
            },
        )], 
        Mock(content="answer", id="unit_test_id")
    )

    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: mock_service

    response = unit_client.post(
        "/api/v1/query", 
        json={"question": "test"}
    )

    assert response.status_code == 200
    data = response.json()

    assert data["answer"] == "answer"
    assert len(data["sources"]) == 1
