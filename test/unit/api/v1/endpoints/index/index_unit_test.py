import pytest

from src.core.exceptions import BadRequestError


@pytest.mark.unit
def test_index_rebuild_returns_400_when_sources_not_found(
    unit_client,
    make_index_mocks, 
):
    make_index_mocks(
        service_side_effect = BadRequestError(
            detail="An error occured while trying to build index: " \
            "no supported sources found",
            code="NO_SOURCES_FOUND",
        )
    )

    response = unit_client.post("/api/v1/index/rebuild")

    assert response.status_code == 400
    assert response.json()["code"] == "NO_SOURCES_FOUND"

@pytest.mark.unit
def test_index_rebuild_returns_503_when_ollama_is_unavailable(
    unit_client,
    make_index_mocks,
):
    make_index_mocks(
        service_side_effect = ConnectionError()
    )

    response = unit_client.post("/api/v1/index/rebuild")

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == (
        "Embedding provider is unavailable, try again later"
        )
    assert data["code"] == "OLLAMA_UNAVAILABLE"
