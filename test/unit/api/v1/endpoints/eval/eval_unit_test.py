from unittest.mock import Mock

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from src.core.dependencies import get_eval_llm, get_eval_embeddings


def test_eval_run_eval_llm_is_not_ready_returns_503(unit_client):
    eval_embeddings = Mock(spec=HuggingFaceEmbeddings)

    unit_client.app.dependency_overrides[get_eval_llm] = lambda: None
    unit_client.app.dependency_overrides[
        get_eval_embeddings
    ] = lambda: eval_embeddings

    response = unit_client.post(
        "/api/v1/eval/run",
        json={"request_id": "test_request_id"},
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == "Evaluation LLM is unavailable"
    assert data["code"] == "EVAL_LLM_UNAVAILABLE"

def test_eval_run_eval_embeddings_are_not_ready_returns_503(
    unit_client
):
    eval_llm = Mock(spec=ChatOllama)
    
    unit_client.app.dependency_overrides[get_eval_llm] = lambda: eval_llm
    unit_client.app.dependency_overrides[get_eval_embeddings] = lambda: None

    response = unit_client.post(
        "/api/v1/eval/run",
        json={"request_id": "test_request_id"},
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == "Evaluation embeddings are unavailable"
    assert data["code"] == "EVAL_EMBEDDINGS_UNAVAILABLE"