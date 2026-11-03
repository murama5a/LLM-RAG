def test_eval_run_returns_400_when_reference_not_found(integration_client):
    query_response = integration_client.post(
        "/api/v1/query", 
        json={"question": "ping"},
    )
        
    response = integration_client.post(
        "/api/v1/eval/run", 
        json={"request_id": query_response.json()["request_id"]},
    )
    
    assert response.status_code == 400
    data = response.json()

    assert data["detail"] == (
        "No reference exists in the current testset, "
        "reference is required for evaluation"
    )
    assert data["code"] == "REFERENCE_REQUIRED"

def test_eval_run_returns_404_when_request_id_not_found(integration_client):
    response = integration_client.post(
        "/api/v1/eval/run", 
        json={"request_id": "test_request_id"},
    )
    
    assert response.status_code == 404
    data = response.json()

    assert data["detail"] == (
        "Request with the provided ID not found"
    )
    assert data["code"] == "REQUEST_ID_NOT_FOUND"
