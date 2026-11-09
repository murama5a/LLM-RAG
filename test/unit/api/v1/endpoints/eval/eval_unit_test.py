from unittest.mock import Mock

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from pandas import DataFrame

from src.core.dependencies import (
    get_eval_buffer,
    get_eval_service, 
)
from src.services.eval.service import EvalService


def test_eval_run_returns_200(unit_client, mocker):   
    mock_scores = DataFrame({
        "faithfulness": [0.9],
        "answer_relevancy": [0.8],
        "llm_context_precision_with_reference": [0.7],
        "context_recall": [1.0],
    })
    
    mocker.patch(
        "src.services.eval.service.evaluate_answer", 
        return_value=mock_scores
    )

    eval_service = EvalService(
        eval_llm=Mock(spec=ChatOllama),
        eval_embeddings=Mock(spec=HuggingFaceEmbeddings),
    )

    unit_client.app.dependency_overrides[
        get_eval_service
    ] = lambda: eval_service

    unit_client.app.dependency_overrides[get_eval_buffer] = lambda: {
        "test_request_id": {
            "trace_id": "trace_123",
            "question": "test question",
            "answer": "test answer",
            "contexts": ["ctx1", "ctx2"],
            "reference": "test reference",
        }
    }
    
    response = unit_client.post(
        "/api/v1/eval/run",
        json={"request_id": "test_request_id"},
    )
        
    assert response.status_code == 200
    data = response.json()

    response_fields = {"request_id", "judge_model", "evaluated_at"}
    
    assert response_fields.issubset(data.keys()) 
    assert len(data["metrics"]) > 0
    
    assert data["metrics"]["faithfulness"] == 0.9
    assert data["metrics"]["answer_relevancy"] == 0.8
    assert data["metrics"][
        "llm_context_precision_with_reference"
    ] == 0.7
    assert data["metrics"]["context_recall"] == 1.0

def test_eval_run_eval_service_is_not_ready_returns_503(unit_client):
    unit_client.app.dependency_overrides[
        get_eval_service
    ] = lambda: None

    response = unit_client.post(
        "/api/v1/eval/run",
        json={"request_id": "test_request_id"},
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == (
        "Eval service is not ready: LLM/embeddings are unavailable"
    )
    assert data["code"] == "EVAL_SERVICE_NOT_READY"
