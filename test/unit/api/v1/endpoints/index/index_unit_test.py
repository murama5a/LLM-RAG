from unittest.mock import Mock

from src.core.exceptions import BadRequestError
from src.services.rag_service import RagService


def test_index_rebuild_rag_service_is_not_ready_returns_503(
    unit_client,
    make_index_mocks,
):
    make_index_mocks(mock_service=None)

    response = unit_client.post("/api/v1/index/rebuild")
    assert response.status_code == 503

    error = response.json()
    assert error["detail"] == (
        "Service is not ready: LLM/embeddings are unavailable"
    )
    assert error["code"] == "SERVICE_NOT_READY"

def test_index_rebuild_ollama_is_unavailable_returns_503(
    unit_client,
    make_index_mocks,
):
    make_index_mocks(
        mock_service=Mock(spec=RagService),
        service_side_effect = ConnectionError()
    )

    response = unit_client.post("/api/v1/index/rebuild")
    assert response.status_code == 503

    data = response.json()
    assert data["detail"] == (
        "Embedding provider is unavailable, try again later"
    )
    assert data["code"] == "OLLAMA_UNAVAILABLE"

def test_index_rebuild_sources_not_found_returns_400(
    unit_client,
    make_index_mocks, 
):
    make_index_mocks(
        mock_service=Mock(spec=RagService),
        service_side_effect = BadRequestError(
            detail="An error occured while trying to build index: " \
            "no supported sources found",
            code="NO_SOURCES_FOUND",
        )
    )

    response = unit_client.post("/api/v1/index/rebuild")

    assert response.status_code == 400
    assert response.json()["code"] == "NO_SOURCES_FOUND"
