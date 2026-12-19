import pytest
from unittest.mock import AsyncMock, Mock

from langfuse import Langfuse
from langfuse._client.datasets import DatasetClient
from langfuse.api.commons.errors.not_found_error import (
    NotFoundError as LangfuseNotFoundError
)
from langfuse.experiment import EvaluatorFunction, TaskFunction
from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import InstructorBaseRagasLLM

from src.api.v1.dto.query import TimingBreakdown
from src.core.enums import ChunkRelevancyIndex
from src.core.exceptions import NotFoundError, ServiceError
from src.pipelines.rag.service import RagData, RagPipeline
from src.services.evaluation.service import EvaluationService
from src.services.experiment.schemas import ExperimentData
from src.services.experiment.service import ExperimentService
from src.services.generator.service import GeneratorService
from src.services.model_registry.service import ModelRegistryService
from src.services.retrieval.service import RetrievalService


def test_get_or_create_dataset_langfuse_is_unavailable_returns_none(
    mocker,
):
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    dataset_name = "definitely_existing_dataset_xyz.csv"

    mocker.patch(
        "src.services.experiment.service.get_client",
        side_effect=ConnectionError()
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    result = service._get_or_create_dataset(dataset_name)

    assert result is None


def test_get_or_create_dataset_raises_exception_returns_none(mocker):
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    dataset_name = "definitely_existing_dataset_xyz.csv"

    mock_client = Mock(spec=Langfuse)
    mock_client.get_dataset.side_effect = Exception()

    mocker.patch(
        "src.services.experiment.service.get_client",
        return_value=mock_client
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    result = service._get_or_create_dataset(dataset_name)

    assert result is None


def test_get_or_create_dataset_creation_raises_exception_returns_none(
    mocker,
):
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    dataset_name = "definitely_existing_dataset_xyz.csv"

    mock_client = Mock(spec=Langfuse)
    mock_client.get_dataset.side_effect = LangfuseNotFoundError(
        body="not found",
    )
    mock_client.create_dataset.side_effect = Exception()

    mocker.patch(
        "src.services.experiment.service.get_client",
        return_value=mock_client
    )

    testset = {
        "question1": "reference1",
        "question2": "reference2",
        "question3": "reference3",
    }

    mocker.patch(
        "src.services.experiment.service.load_reference_map",
        return_value=testset
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    result = service._get_or_create_dataset(dataset_name)

    assert result is None


def test_get_or_create_dataset_item_creation_raises_exception_returns_none(
    mocker,
):
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    dataset_name = "definitely_existing_dataset_xyz.csv"

    mock_client = Mock(spec=Langfuse)
    mock_client.get_dataset.side_effect = LangfuseNotFoundError(
        body="not found",
    )
    mock_client.create_dataset_item.side_effect = Exception()

    mocker.patch(
        "src.services.experiment.service.get_client",
        return_value=mock_client
    )

    testset = {
        "question1": "reference1",
        "question2": "reference2",
        "question3": "reference3",
    }

    mocker.patch(
        "src.services.experiment.service.load_reference_map",
        return_value=testset
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    result = service._get_or_create_dataset(dataset_name)

    assert result is None


def test_get_or_create_dataset_returns_existing_dataset(mocker):
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    mock_client = Mock(spec=Langfuse)
    mock_client.get_dataset.return_value = mock_client

    mocker.patch(
        "src.services.experiment.service.get_client",
        return_value=mock_client
    )

    mock_method = mocker.patch(
        "src.services.experiment.service.load_reference_map"
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    service._get_or_create_dataset(
        "definitely_existing_dataset_xyz.csv"
    )

    mock_method.assert_not_called()


def test_get_or_create_dataset_returns_created_dataset(mocker):
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    dataset_name = "definitely_existing_dataset_xyz.csv"
    created_dataset_mock = Mock(spec=DatasetClient)

    mock_client = Mock(spec=Langfuse)
    mock_client.get_dataset.side_effect = [
        LangfuseNotFoundError(body="not found"),
        created_dataset_mock,
    ]

    mocker.patch(
        "src.services.experiment.service.get_client",
        return_value=mock_client
    )

    testset = {
        "question1": "reference1",
        "question2": "reference2",
        "question3": "reference3",
    }

    mocker.patch(
        "src.services.experiment.service.load_reference_map",
        return_value=testset
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    result = service._get_or_create_dataset(dataset_name)

    assert result is created_dataset_mock

    mock_client.create_dataset.assert_called_once()
    assert mock_client.create_dataset_item.call_count == len(testset)

    for i, (question, reference) in enumerate(testset.items()):
        call = mock_client.create_dataset_item.call_args_list[i]

        assert call.kwargs["dataset_name"] == dataset_name
        assert call.kwargs["input"] == question
        assert call.kwargs["expected_output"] == reference


def test_get_or_create_dataset_testset_not_exists_returns_not_found(mocker):
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    dataset_name = "definitely_not_existing_dataset_xyz.csv"

    mock_client = Mock(spec=Langfuse)
    mock_client.get_dataset.side_effect = LangfuseNotFoundError(
        body="not found"
    )

    mocker.patch(
        "src.services.experiment.service.get_client",
        return_value=mock_client
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(NotFoundError) as error:
        service._get_or_create_dataset(dataset_name)

    assert error.value.status_code == 404
    assert error.value.detail == f"testset not found: {dataset_name}"
    assert error.value.code == "TESTSET_NOT_FOUND"


@pytest.mark.asyncio
async def test_make_ragas_evaluator_returns_evaluation():
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    score = 0.9

    metric = Mock()
    metric.name = "faithfulness"
    metric.ascore = AsyncMock(return_value=Mock(value=score))

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    evaluator = service._make_ragas_evaluator(metric)

    result = await evaluator(
        input="question",
        output={
            "answer": "answer",
            "contexts": ["ctx1", "ctx2"],
        },
        expected_output="response",
    )

    assert result.name == metric.name
    assert result.value == score


@pytest.mark.asyncio
async def test_make_ragas_evaluator_scoring_fails_raises_exception():
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    exception_details = "evaluation_fails"

    metric = Mock()
    metric.name = "answer_relevancy"
    metric.ascore.side_effect = ValueError(exception_details)

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(ValueError) as exception:
        evaluator = service._make_ragas_evaluator(metric)

        await evaluator(
            input="question",
            output={
                "answer": "answer",
                "contexts": ["ctx1", "ctx2"],
            },
            expected_output="response",
        )

    assert isinstance(exception.value, ValueError)
    assert str(exception.value) == exception_details


@pytest.mark.parametrize(
    "prompt, reasoning",
    [
        ("definitely_existing_prompt.csv", False),
        (None, True),
    ],
    ids=[
        "run_with_prompt_and reasoning",
        "run_with_no_prompt_and reasoning",
    ]
)
def test_make_rag_task_returns_answer_and_contexts(mocker, prompt, reasoning):
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    mock_result = RagData(
        request_id="test_requst_id",
        answer="answer",
        contexts=["ctx1", "ctx2"],
        docs=[Mock()],
        timings=TimingBreakdown(
            retrieval_ms=10,
            reranking_ms=20,
            prompt_ms=2,
            generation_ms=200,
            total_ms=232,
        ),
        chunk_relevancy=ChunkRelevancyIndex.HIGH,
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    run_mocker = mocker.patch.object(
        pipeline,
        "run",
        return_value=mock_result
    )

    rag_task = service._make_rag_task(
        rag_pipeline=pipeline,
        prompt=prompt,
        reasoning=reasoning,
    )

    mock_item = Mock()
    mock_item.input = "question"

    result = rag_task(item=mock_item)

    assert result["answer"] == mock_result.answer
    assert result["contexts"] == mock_result.contexts

    run_mocker.assert_called_once()
    call_args = run_mocker.call_args

    assert call_args.kwargs["question"] == mock_item.input
    assert call_args.kwargs["prompt"] == prompt
    assert call_args.kwargs["reasoning"] == reasoning


def test_prepare_experiment_data_invalid_prompt_returns_not_found():
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(NotFoundError) as error:
        prompt = "definitely_not_a_prompt_xyz.yaml"

        service.prepare_experiment_data(
            dataset_name="definitely_existing_dataset_xyz",
            requested_metrics=["context_recall"],
            prompt=prompt,
            reasoning=False,
        )

    assert error.value.status_code == 404
    assert error.value.detail == f"Prompt not found: {prompt}"
    assert error.value.code == "PROMPT_NOT_FOUND"


def test_prepare_experiment_data_llm_is_not_ready_raises_service_error(
    mocker,
):
    mocker.patch.object(
        ExperimentService,
        "_validate_prompt",
        return_value=None
    )

    mocker.patch.object(
        ExperimentService,
        "_get_or_create_dataset",
        return_value=Mock(spec=DatasetClient)
    )

    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.evaluation_llm = None

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=model_registry_mock,
    )

    with pytest.raises(ServiceError) as error:
        service.prepare_experiment_data(
            dataset_name="definitely_existing_dataset_xyz",
            requested_metrics=["context_recall"],
            prompt="definitely_existing_prompt_xyz",
            reasoning=False,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "evaluation LLM is unavailable"
    assert error.value.code == "EVALUATION_LLM_NOT_READY"


def test_prepare_experiment_data_embeddings_are_not_ready_raises_service_error(
    mocker,
):
    mocker.patch.object(
        ExperimentService,
        "_validate_prompt",
        return_value=None
    )

    mocker.patch.object(
        ExperimentService,
        "_get_or_create_dataset",
        return_value=Mock(spec=DatasetClient)
    )

    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.evaluation_embeddings = None

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=model_registry_mock,
    )

    with pytest.raises(ServiceError) as error:
        service.prepare_experiment_data(
            dataset_name="definitely_existing_dataset_xyz",
            requested_metrics=["context_recall"],
            prompt="definitely_existing_prompt_xyz",
            reasoning=False,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "evaluation embeddings are unavailable"
    assert error.value.code == "EVALUATION_EMBEDDINGS_NOT_READY"


def test_prepare_experiment_data_langfuse_is_unavailable_raises_service_error(
    mocker,
):
    mocker.patch.object(
        ExperimentService,
        "_validate_prompt",
        return_value=None
    )

    mocker.patch(
        "src.services.experiment.service.build_metrics",
        return_value=[Mock(), Mock()],
    )

    mocker.patch.object(
        ExperimentService,
        "_get_or_create_dataset",
        return_value=None
    )

    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(ServiceError) as error:
        service.prepare_experiment_data(
            dataset_name="definitely_existing_dataset_xyz",
            requested_metrics=["context_recall"],
            prompt="definitely_existing_prompt_xyz",
            reasoning=False,
        )

    assert error.value.status_code == 503
    assert error.value.detail == (
        "langfuse is unavailable, dataset is not loaded/created"
    )
    assert error.value.code == "LANGFUSE_UNAVAILABLE"


@pytest.mark.parametrize(
    "metrics, prompt",
    [
        (["context_recall"], "definitely_existing_prompt"),
        (["context_recall"], None),
        (None, "definitely_existing_prompt"),
        (None, None),
    ],
    ids=[
        "metrics_prompt",
        "metrics_no_prompt",
        "no_metrics_prompt",
        "no_metrics_no_prompt",
    ]
)
def test_prepare_experiment_data_returns_experiment_data(
    mocker,
    metrics,
    prompt,
):
    def fake_build_metrics(eval_llm, eval_embeddings, requested_metrics=None):
        names = requested_metrics or [
            "faithfulness",
            "context_precision",
            "context_recall",
            "answer_relevancy"
        ]

        mocks = []

        for name in names:
            m = Mock()
            m.name = name
            m.ascore = AsyncMock(return_value=Mock(value=0.5))
            mocks.append(m)
        return mocks

    mocker.patch.object(
        ExperimentService,
        "_validate_prompt",
        return_value=None
    )

    mocker.patch(
        "src.services.experiment.service.build_metrics",
        side_effect=fake_build_metrics,
    )

    mocker.patch.object(
        ExperimentService,
        "_get_or_create_dataset",
        return_value=Mock(spec=DatasetClient)
    )

    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    model_registry = Mock(spec=ModelRegistryService)
    model_registry.evaluation_llm = Mock(spec=InstructorBaseRagasLLM)
    model_registry.evaluation_embeddings = Mock(spec=BaseRagasEmbedding)

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=model_registry,
    )

    data = service.prepare_experiment_data(
        dataset_name="definitely_existing_dataset_xyz",
        requested_metrics=metrics,
        prompt=prompt,
        reasoning=False,
    )

    assert isinstance(data, ExperimentData)
    assert isinstance(data.dataset, DatasetClient)
    assert (
        isinstance(data.run_name, str) and
        data.run_name.startswith("experiment--")
    )
    assert (
        isinstance(data.evaluators, list) and
        len(data.evaluators) > 0
    )
    assert callable(data.task)


@pytest.mark.asyncio
async def test_run_experiment_async():
    evaluation_mock = Mock(spec=EvaluationService)

    pipeline = RagPipeline(
        retrieval_service=Mock(spec=RetrievalService),
        generator_service=Mock(spec=GeneratorService),
        evaluation_service=evaluation_mock,
    )

    service = ExperimentService(
        rag_pipeline=pipeline,
        evaluation_service=evaluation_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    dataset_mock = Mock(spec=DatasetClient)
    task_mock = Mock(spec=TaskFunction)
    evaluators_mock = [Mock(spec=EvaluatorFunction)]

    dataset_name = "definitely_existing_dataset_xyz"
    run_name = "run_123"

    await service.run_experiment_async(
        dataset=dataset_mock,
        name=dataset_name,
        run_name=run_name,
        task=task_mock,
        evaluators=evaluators_mock,
    )

    dataset_mock.run_experiment.assert_called_once_with(
        name=dataset_name,
        run_name=run_name,
        task=task_mock,
        evaluators=evaluators_mock,
    )
