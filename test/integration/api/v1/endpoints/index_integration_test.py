def test_index_rebuild_returns_ok(integration_client):
    response = integration_client.post("/api/v1/index/rebuild")
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "rebuilt"
    assert data["total_chunks"] >= 0
