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
            requested_metrics=["context_recall"],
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

    mocker.patch("pathlib.Path.exists", return_value=False)

    mock_service = ExperimentService(
        rag_service=Mock(spec=RagService),
        eval_service=Mock(spec=EvalService),
    )

    dataset_name = "definitely_not_existing_dataset_xyz.csv"

    with pytest.raises(NotFoundError) as error:
        mock_service.prepare_experiment_data(
            dataset_name=dataset_name,
            requested_metrics=["context_recall"],
            prompt="definitely_existing_prompt_xyz.yaml",
        )

    assert error.value.status_code == 404
    assert error.value.detail == f"testset not found: {dataset_name}"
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
            requested_metrics=["context_recall", invalid_metric_name],
            prompt="definitely_existing_prompt_xyz.yaml",
        )

    assert error.value.status_code == 400
    assert invalid_metric_name in error.value.detail
    assert error.value.code == "METRICS_NOT_RECOGNIZED"


@pytest.mark.parametrize(
    ("metrics", "prompt", "gen_llm"),
    [
        (
            ["context_recall"],
            "definitely_existing_prompt.csv",
            Mock(spec=ChatOllama)
        ),
        (["context_recall"], "definitely_existing_prompt.csv", None),
        (["context_recall"], None, Mock(spec=ChatOllama)),
        (["context_recall"], None, None),
        (None, "definitely_existing_prompt.csv", Mock(spec=ChatOllama)),
        (None, "definitely_existing_prompt.csv", None),
        (None, None, Mock(spec=ChatOllama)),
        (None, None, None),
    ],
    ids=[
        "metrics_prompt_gen_llm",
        "metrics_prompt_no_gen_llm",
        "metrics_no_prompt_gen_llm",
        "metrics_no_prompt_no_gen_llm",
        "no_metrics_prompt_gen_llm",
        "no_metrics_prompt_no_gen_llm",
        "no_metrics_no_prompt_gen_llm",
        "no_metrics_no_prompt_no_gen_llm",
    ]
)
def test_prepare_experiment_data_returns_experiment_data(
    mocker,
    metrics,
    prompt,
    gen_llm,
):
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

    spy_run = mocker.spy(mock_service, "prepare_experiment_data")

    data = mock_service.prepare_experiment_data(
        dataset_name="definitely_existing_dataset_xyz.csv",
        requested_metrics=metrics,
        prompt=prompt,
        gen_llm=gen_llm,
    )

    assert spy_run.call_args.kwargs["requested_metrics"] is metrics
    assert spy_run.call_args.kwargs["gen_llm"] is gen_llm
    assert spy_run.call_args.kwargs["prompt"] == prompt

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
