def test_health_returns_ok(integration_client):
    response = integration_client.get("/api/v1/health")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "healthy"

    services = [
        "cross_encoder",
        "evaluation_embeddings",
        "evaluation_llm",
        "generation_embeddings",
        "generation_llm",
        "observer",
        "rag",
        "vectorstore",
    ]

    for service in services:
        assert service in data["services"]
        assert data["services"][service]["status"] == "healthy"
