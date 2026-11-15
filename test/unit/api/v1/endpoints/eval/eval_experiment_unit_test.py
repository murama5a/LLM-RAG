import pytest
import re
from unittest.mock import Mock

from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langfuse._client.datasets import DatasetClient

from src.api.v1.dto.eval import RunStatus
from src.core.dependencies import get_experiment_service
from src.services.eval.experiment.service import ExperimentService
from src.services.eval.run.service import EvalService
from src.services.rag.service import RagService


@pytest.mark.parametrize(
    "prompt, metrics",
    [
        ("definitely_existing_prompt_xyz.yaml", ["llm_context_recall"],),
        ("definitely_existing_prompt_xyz.yaml", None),
        (None, ["llm_context_recall"],),
        (None, None),
    ],
    ids=[
        "request_with_dataset_prompt_and_metrics",
        "request_with_dataset_and_prompt",
        "request_with_dataset_and_metrics",
        "request_with_dataset_only",
    ],
)
def test_eval_experiment_returns_200(unit_client, mocker, prompt, metrics):
    mock_eval_service = EvalService(
        eval_llm=Mock(spec=ChatOllama),
        eval_embeddings=Mock(spec=HuggingFaceEmbeddings),
    )

    mock_service = ExperimentService(
        rag_service=Mock(spec=RagService),
        eval_service=mock_eval_service,
    )

    mocker.patch.object(
        ExperimentService,
        "_validate_prompt",
        return_value=None,
    )

    mocker.patch(
        "src.services.eval.experiment.service.get_or_create_dataset",
        return_value=Mock(spec=DatasetClient),
    )

    unit_client.app.dependency_overrides[
        get_experiment_service
    ] = lambda: mock_service

    response = unit_client.post(
        url="/api/v1/eval/experiment",
        json={
            "dataset": "definitely_existing_dataset_xyz.csv",
            "prompt": prompt,
            "metrics": metrics
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert "started_at" in data.keys()
    assert data["status"] == RunStatus.OK
    assert re.match(r"^lf_run--[0-9a-f-]{36}$", data["run_name"])


def test_eval_experiment_service_is_not_ready_returns_503(unit_client):
    unit_client.app.dependency_overrides[
        get_experiment_service
    ] = lambda: None

    response = unit_client.post(
        url="/api/v1/eval/experiment",
        json={
            "dataset": "definitely_existing_dataset_xyz.csv",
            "prompt": "definitely_existing_prompt_xyz.yaml",
            "metrics": ["llm_context_recall"]
        },
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == (
        "Experiment service is not ready: core services are not initialized"
    )
    assert data["code"] == "EXPERIMENT_SERVICE_NOT_READY"
