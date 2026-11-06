from src.core.dependencies import (
    get_eval_embeddings,
    get_eval_llm,
    get_gen_embeddings,
    get_rag_service,
)

def test_health_rag_service_is_not_ready_returns_status_unhealthy(
    unit_client
):
    unit_client.app.dependency_overrides[
        get_eval_llm
    ] = lambda: None

    unit_client.app.dependency_overrides[
        get_eval_embeddings
    ] = lambda: None

    unit_client.app.dependency_overrides[
        get_gen_embeddings
    ] = lambda: None
    
    unit_client.app.dependency_overrides[
        get_rag_service
    ] = lambda: None

    response = unit_client.get("/api/v1/health")
    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "unhealthy"

    services = [
        "cross_encoder",
        "evaluation_embeddings",
        "evaluation_llm",
        "generation_embeddings",
        "generation_llm",
        "rag",
        "vectorstore",
    ]
    
    for service in services:
        assert service in data["services"]
        assert data["services"][service]["status"] == "unhealthy"