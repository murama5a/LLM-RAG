import pytest
from unittest.mock import Mock

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langfuse import Langfuse
from langfuse._client.datasets import DatasetClient
from langfuse.api.commons.errors.not_found_error import (
    NotFoundError as LangfuseNotFoundError
)

from src.core.exceptions import NotFoundError, BadRequestError
from src.services.eval.experiment.schemas import ExperimentData
from src.services.eval.experiment.service import ExperimentService
from src.services.eval.run.service import EvalService
from src.services.rag.service import RagService


def test_prepare_experiment_data_invalid_prompt_returns_not_found():
    mock_service = ExperimentService(
        rag_service=Mock(spec=RagService),
        eval_service=Mock(spec=EvalService),
    )

    with pytest.raises(NotFoundError) as error:
        prompt = "definitely_not_a_prompt_xyz.yaml"

        mock_service.prepare_experiment_data(
            dataset_name="definitely_existing_dataset_xyz.csv",
            requested_metrics=["llm_context_recall"],
            prompt=prompt,
        )

    assert error.value.status_code == 404
    assert error.value.detail == f"Prompt not found: {prompt}"
    assert error.value.code == "PROMPT_NOT_FOUND"


def test_prepare_experiment_data_testset_not_exists_returns_not_found(mocker):
    mocker.patch.object(
        ExperimentService,
        "_validate_prompt",
        return_value=None,
    )

    mock_client = Mock(spec=Langfuse)
    mock_client.get_dataset.side_effect = LangfuseNotFoundError(
        body="not found"
    )

    mocker.patch(
        "src.evaluation.experiments.experiment.get_client",
        return_value=mock_client,
    )

    mocker.patch(
        "src.evaluation.experiments.experiment.load_existing_testset",
        return_value=None,
    )

    mock_service = ExperimentService(
        rag_service=Mock(spec=RagService),
        eval_service=Mock(spec=EvalService),
    )

    dataset_name = "definitely_not_existing_dataset_xyz.csv"

    with pytest.raises(NotFoundError) as error:
        mock_service.prepare_experiment_data(
            dataset_name=dataset_name,
            requested_metrics=["llm_context_recall"],
            prompt="definitely_existing_prompt_xyz.yaml",
        )

    assert error.value.status_code == 404
    assert error.value.detail == (
        f"Unable to create dataset, testset not found: {dataset_name}"
    )
    assert error.value.code == "TESTSET_NOT_FOUND"


def test_prepare_experiment_data_invalid_metrics_returns_bad_request(mocker):
    mocker.patch.object(
        ExperimentService,
        "_validate_prompt",
        return_value=None,
    )

    mocker.patch(
        "src.services.eval.experiment.service.get_or_create_dataset",
        return_value=Mock(spec=DatasetClient),
    )

    mock_eval_service = EvalService(
        eval_llm=Mock(spec=ChatOllama),
        eval_embeddings=Mock(spec=HuggingFaceEmbeddings),
    )

    mock_service = ExperimentService(
        rag_service=Mock(spec=RagService),
        eval_service=mock_eval_service,
    )

    invalid_metric_name = "faitfulnesss"

    with pytest.raises(BadRequestError) as error:
        mock_service.prepare_experiment_data(
            dataset_name="definitely_existing_dataset_xyz.csv",
            requested_metrics=["llm_context_recall", invalid_metric_name],
            prompt="definitely_existing_prompt_xyz.yaml",
        )

    assert error.value.status_code == 400
    assert invalid_metric_name in error.value.detail
    assert error.value.code == "METRICS_NOT_RECOGNIZED"


def test_prepare_experiment_data_returns_experiment_data(mocker):
    mocker.patch.object(
        ExperimentService,
        "_validate_prompt",
        return_value=None,
    )

    mocker.patch(
        "src.services.eval.experiment.service.get_or_create_dataset",
        return_value=Mock(spec=DatasetClient),
    )

    mock_eval_service = EvalService(
        eval_llm=Mock(spec=ChatOllama),
        eval_embeddings=Mock(spec=HuggingFaceEmbeddings),
    )

    mock_service = ExperimentService(
        rag_service=Mock(spec=RagService),
        eval_service=mock_eval_service,
    )

    data = mock_service.prepare_experiment_data(
        dataset_name="definitely_existing_dataset_xyz.csv",
        requested_metrics=["llm_context_recall"],
        prompt="definitely_existing_prompt_xyz.yaml",
    )

    assert isinstance(data, ExperimentData)
    assert isinstance(data.dataset, DatasetClient)
    assert (
        isinstance(data.run_name, str) and
        data.run_name.startswith("lf_run--")
    )
    assert (
        isinstance(data.evaluators, list) and
        len(data.evaluators) > 0
    )
    assert callable(data.task)
