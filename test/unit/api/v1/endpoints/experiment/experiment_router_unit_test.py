import pytest
from unittest.mock import AsyncMock, Mock

from langfuse._client.datasets import DatasetClient
from langfuse.experiment import EvaluatorFunction, TaskFunction

from src.api.v1.dto.experiment import RunStatus
from src.core.dependencies import get_experiment_service
from src.pipelines.rag.service import RagPipeline
from src.services.evaluation.service import EvaluationService
from src.services.experiment.schemas import ExperimentData
from src.services.experiment.service import ExperimentService
from src.services.model_registry.service import ModelRegistryService


@pytest.mark.parametrize(
    "prompt, metrics",
    [
        ("definitely_existing_prompt_xyz.yaml", ["context_recall"],),
        ("definitely_existing_prompt_xyz.yaml", None),
        (None, ["context_recall"],),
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
    experiment_data = ExperimentData(
        dataset=Mock(spec=DatasetClient),
        run_name="test_experiment_run_xyz",
        task=Mock(spec=TaskFunction),
        evaluators=[Mock(spec=EvaluatorFunction)],
    )

    prepare_experiment_data_mocker = mocker.patch.object(
        ExperimentService,
        "prepare_experiment_data",
        return_value=experiment_data,
    )

    run_experiment_async_mocker = mocker.patch.object(
        ExperimentService,
        "run_experiment_async",
        new_callable=AsyncMock
    )

    service = ExperimentService(
        rag_pipeline=Mock(spec=RagPipeline),
        evaluation_service=Mock(spec=EvaluationService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    unit_client.app.dependency_overrides[
        get_experiment_service
    ] = lambda: service

    dataset_name = "definitely_existing_dataset_xyz.csv"
    reasoning = False

    response = unit_client.post(
        url="/api/v1/eval/experiment",
        json={
            "dataset": dataset_name,
            "prompt": prompt,
            "reasoning": reasoning,
            "metrics": metrics,
        },
    )

    prepare_experiment_data_mocker.assert_called_once_with(
        dataset_name=dataset_name,
        requested_metrics=metrics,
        prompt=prompt,
        reasoning=reasoning,
    )

    run_experiment_async_mocker.assert_called_once_with(
        dataset=experiment_data.dataset,
        name=dataset_name,
        run_name=experiment_data.run_name,
        task=experiment_data.task,
        evaluators=experiment_data.evaluators,
    )

    assert response.status_code == 200

    data = response.json()
    assert "started_at" in data.keys()
    assert data["status"] == RunStatus.OK
    assert data["run_name"] == experiment_data.run_name


def test_eval_experiment_service_is_not_ready_returns_503(unit_client):
    unit_client.app.dependency_overrides[
        get_experiment_service
    ] = lambda: None

    response = unit_client.post(
        url="/api/v1/eval/experiment",
        json={
            "dataset": "definitely_existing_dataset_xyz.csv",
            "prompt": "definitely_existing_prompt_xyz.yaml",
            "metrics": ["context_recall"],
        },
    )

    assert response.status_code == 503
    data = response.json()

    assert data["detail"] == (
        "Experiment service is not ready: core services are not initialized"
    )
    assert data["code"] == "EXPERIMENT_SERVICE_NOT_READY"
