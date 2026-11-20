def test_index_rebuild_returns_ok(integration_client):
    response = integration_client.post(
        url="/api/v1/index/rebuild",
        json={
            "batch_size": 64,
            "chunk_size": 1000,
            "chunk_overlap": 200,
        },
    )
    assert response.status_code == 200

    data = response.json()
    assert data["status"] == "rebuilt"
    assert data["total_chunks"] >= 0
