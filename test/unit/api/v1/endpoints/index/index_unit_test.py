from unittest.mock import Mock

from src.core.dependencies import get_rag_service
from src.services.rag.service import RagService


def test_index_rebuild_rag_service_is_not_ready_returns_503(unit_client):
    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: None

    response = unit_client.post(
        url="/api/v1/index/rebuild",
        json={
            "batch_size": 64,
            "chunk_size": 1000,
            "chunk_overlap": 200,
        }
    )
    assert response.status_code == 503

    error = response.json()
    assert error["detail"] == (
        "RAG service is not ready: LLM/embeddings are unavailable"
    )
    assert error["code"] == "RAG_SERVICE_NOT_READY"


def test_index_rebuild_success_returns_200(unit_client):
    mock_service = Mock(spec=RagService)
    mock_service.chunks = [Mock(), Mock()]

    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: mock_service

    response = unit_client.post(
        url="/api/v1/index/rebuild",
        json={
            "batch_size": 64,
            "chunk_size": 1000,
            "chunk_overlap": 200,
        }
    )
    assert response.status_code == 200
