from unittest.mock import Mock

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
        "Service is not ready: LLM/embeddings are unavailable"
    )
    assert data["code"] == "SERVICE_NOT_READY"
       
def test_query_index_is_not_ready_returns_503(unit_client):
    mock_service = RagService(reranker=None, gen_llm=None)
    mock_service._index = None

    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: mock_service

    response = unit_client.post(
        "/api/v1/query", 
        json={"question": "ping"},
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == (
        "Index not exists, add sources (if not any) and rebuild the index"
    )
    assert data["code"] == "INDEX_NOT_READY"

def test_query_ollama_is_unavailable_returns_503(unit_client):
    mock_service = Mock(spec=RagService)
    mock_service.run.side_effect = ConnectionError()

    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: mock_service
        
    response = unit_client.post(
        "/api/v1/query", 
        json={"question": "ping"},
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == (
        "Generation LLM provider is unavailable, try again later"
    )
    assert data["code"] == "OLLAMA_UNAVAILABLE"
