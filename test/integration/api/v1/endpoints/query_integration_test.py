def test_query_returns_answer(integration_client):
    response = integration_client.post(
        "/api/v1/query", 
        json={"question": "ping"}
    )
    
    assert response.status_code == 200

    data = response.json()
    assert "answer" in data
    assert data["answer"] == "В контексте нет ответа."
    assert len(data["sources"]) > 0
