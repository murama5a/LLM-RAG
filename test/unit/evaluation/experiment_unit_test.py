import pytest
from unittest.mock import Mock, AsyncMock

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langfuse import Langfuse
from langfuse._client.datasets import DatasetClient
from langfuse.api.commons.errors.not_found_error import (
    NotFoundError as LangfuseNotFoundError
)
from pandas import DataFrame
from sentence_transformers import CrossEncoder

from src.core.exceptions import NotFoundError
from src.evaluation.experiments.experiment import (
    get_or_create_dataset,
    make_rag_task,
    make_ragas_evaluator,
)
from src.services.rag.service import RagService
from src.services.rag.schemas import QueryResponse, Source


def test_get_or_create_dataset_returns_existing_dataset(mocker):
    mock_client = Mock(spec=Langfuse)

    langfuse_mock = mocker.patch(
        "src.evaluation.experiments.experiment.get_client",
        return_value=mock_client,
    )

    langfuse_mock.get_dataset.return_value = Mock(spec=DatasetClient)

    mock_method = mocker.patch(
        "src.evaluation.experiments.experiment.load_existing_testset",
    )

    get_or_create_dataset("definitely_existing_dataset_xyz.csv")

    mock_method.assert_not_called()


def test_get_or_create_dataset_returns_created_dataset(mocker):
    dataset_name = "definitely_existing_dataset_xyz.csv"

    mock_client = Mock(spec=Langfuse)
    mock_client.get_dataset.side_effect = [
        LangfuseNotFoundError(body="not found"),
        Mock(spec=DatasetClient),
    ]

    mocker.patch(
        "src.evaluation.experiments.experiment.get_client",
        return_value=mock_client,
    )

    testset = DataFrame({
        "user_input": ["question1", "question2", "question3"],
        "reference": ["reference1", "reference2", "reference3"],
    })

    mocker.patch(
        "src.evaluation.experiments.experiment.load_existing_testset",
        return_value=testset
    )

    get_or_create_dataset(dataset_name)

    mock_client.create_dataset.assert_called_once()
    assert mock_client.create_dataset_item.call_count == len(testset)

    for i, row in testset.iterrows():
        call = mock_client.create_dataset_item.call_args_list[i]

        assert call.kwargs["dataset_name"] == dataset_name
        assert call.kwargs["input"] == row["user_input"]
        assert call.kwargs["expected_output"] == row["reference"]


def test_get_or_create_dataset_testset_not_exists_returns_not_found(mocker):
    dataset_name = "definitely_not_existing_dataset_xyz.csv"

    mock_client = Mock(spec=Langfuse)
    mock_client.get_dataset.side_effect = LangfuseNotFoundError(
        body="not found"
    )

    mocker.patch(
        "src.evaluation.experiments.experiment.get_client",
        return_value=mock_client,
    )

    with pytest.raises(NotFoundError) as error:
        get_or_create_dataset(dataset_name)

    assert error.value.status_code == 404
    assert error.value.detail == (
        f"Unable to create dataset, testset not found: {dataset_name}"
    )
    assert error.value.code == "TESTSET_NOT_FOUND"


@pytest.mark.asyncio
async def test_make_ragas_evaluator_returns_evaluation():
    metric = Mock()
    metric.name = "faithfulness"
    metric.single_turn_ascore = AsyncMock(return_value=0.9)

    evaluator = make_ragas_evaluator(metric)

    result = await evaluator(
        input="question",
        output={
            "answer": "answer",
            "contexts": ["ctx1", "ctx2"]
        },
        expected_output="response"
    )

    assert result.name == "faithfulness"
    assert result.value == 0.9


@pytest.mark.asyncio
async def test_make_ragas_evaluator_scoring_fails_raises_exception():
    exception_details = "evaluation_fails"

    metric = Mock()
    metric.name = "response_relevancy"
    metric.single_turn_ascore.side_effect = ValueError(exception_details)

    with pytest.raises(ValueError) as exception:
        evaluator = make_ragas_evaluator(metric)

        await evaluator(
            input="question",
            output={
                "answer": "answer",
                "contexts": ["ctx1", "ctx2"]
            },
            expected_output="response"
        )

    assert isinstance(exception.value, ValueError)
    assert str(exception.value) == exception_details


@pytest.mark.parametrize(
    "prompt",
    [
        "definitely_existing_prompt.csv",
        None
    ],
    ids=[
        "run_with_prompt_specified",
        "run_with_no_prompt_specified",
    ]
)
def test_make_rag_task_returns_answer_and_contexts(mocker, prompt):
    mock_service = RagService(
        reranker=Mock(spec=CrossEncoder),
        gen_llm=Mock(spec=ChatOllama),
        gen_embeddings=Mock(spec=OllamaEmbeddings),
    )

    mock_result = (
        QueryResponse(
            request_id="request_id",
            answer="answer",
            sources=[Mock(spec=Source)]
        ),
        ["ctx1", "ctx2"],
    )

    mocker.patch.object(mock_service, "run", return_value=mock_result)

    rag_task = make_rag_task(
        rag_service=mock_service,
        prompt=prompt,
    )

    mock_item = Mock()
    mock_item.input = "question"

    result = rag_task(item=mock_item)

    assert result["answer"] == mock_result[0].answer
    assert result["contexts"] == mock_result[1]

    mock_service.run.assert_called_once()
    call_args = mock_service.run.call_args

    assert call_args.kwargs["question"] is mock_item.input
    assert call_args.kwargs["prompt"] == prompt
