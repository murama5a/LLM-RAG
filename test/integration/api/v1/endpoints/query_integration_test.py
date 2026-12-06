import pytest


def test_query_returns_answer(integration_client):
    response = integration_client.post(
        "/api/v1/query",
        json={"question": "ping"}
    )

    if response.status_code == 503:
        pytest.skip("Ollama is unavailable")

    assert response.status_code == 200

    data = response.json()
    assert "answer" in data
    assert isinstance(data["answer"], str)
    assert len(data["answer"]) > 0
    assert len(data["sources"]) > 0
