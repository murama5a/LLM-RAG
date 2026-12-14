import pytest


def test_evaluate_query_result_returns_scores(integration_client):
    reference_map = integration_client.app.state.testset_service.reference_map

    if not reference_map:
        pytest.skip(
            "reference_map is empty (Ollama unavailable or no testset)"
        )

    question = sorted(reference_map.keys())[0]

    query_response = integration_client.post(
        "/api/v1/query",
        json={"question": question},
    )

    if query_response.status_code == 503:
        pytest.skip("Ollama is unavailable")

    metric = "context_recall"

    evaluation_response = integration_client.post(
        "/api/v1/eval/run",
        json={
            "request_id": query_response.json()["request_id"],
            "metrics": [metric],
        },
    )

    if evaluation_response.status_code == 503:
        pytest.skip("Ollama is unavailable")

    assert evaluation_response.status_code == 200, query_response.text
    data = evaluation_response.json()

    response_fields = {"request_id", "judge_model", "evaluated_at"}

    assert response_fields.issubset(data.keys())
    assert isinstance(data["metrics"][metric], float)
