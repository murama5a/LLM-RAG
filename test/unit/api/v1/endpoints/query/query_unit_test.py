from unittest.mock import Mock

from src.core.dependencies import get_rag_service
from src.services.rag_service import RagService

       
def test_query_returns_503_when_index_not_ready(unit_client):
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

def test_query_returns_503_when_ollama_is_unavailable(unit_client):
    mock_service = Mock()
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
