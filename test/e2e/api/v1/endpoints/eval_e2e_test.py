import pytest


def test_eval_returns_scores_slow(integration_client):
    reference_map = integration_client.app.state.reference_map

    if not reference_map:
        pytest.skip(
            "reference_map is empty (Ollama unavailable or no testset)"
        )

    question = sorted(reference_map.keys())[0]

    query_response = integration_client.post(
        "/api/v1/query", 
        json={"question": question},
    )
    
    response = integration_client.post(
            "/api/v1/eval/run", 
            json={"request_id": query_response.json()["request_id"]},
        )
        
    assert response.status_code == 200
    data = response.json()

    response_fields = {"request_id", "judge_model", "evaluated_at"}

    assert response_fields.issubset(data.keys()) 
    assert len(data["metrics"]) > 0

    response_metrics = {
        "faithfulness", 
        "answer_relevancy", 
        "llm_context_precision_with_reference",
        "context_recall",
    }

    assert response_metrics.issubset(data["metrics"].keys())
