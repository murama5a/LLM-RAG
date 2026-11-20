import pytest
from unittest.mock import Mock, PropertyMock

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from src.api.v1.dto.health import ServiceStatus
from src.api.v1.endpoints.health.checks import (
    check_evaluation_embeddings,
    check_evaluation_llm,
    check_generation_embeddings,
    check_generation_llm,
    check_observer,
    check_ollama_model,
    check_rag_service,
    check_reranker,
    check_vectorstore,
    compute_overall_status,
)
from src.core.settings import settings
from src.services.eval.run.service import EvalService
from src.services.rag.service import RagService
from test.unit.api.v1.endpoints.health.test_data import (
    HEALTHY_SERVICE,
    IDS_OVERALL_STATUS,
    PARAMS_CHECK_OLLAMA_MODEL,
    PARAMS_OVERALL_STATUS,
    PARAMS_VECTORSTORE_INDEX_IS_LOADED,
    PARAMS_VECTORSTORE_INDEX_IS_NOT_LOADED,
)


@pytest.mark.parametrize(
    "services, expected_status",
    PARAMS_OVERALL_STATUS,
    ids=IDS_OVERALL_STATUS,
)
def test_compute_overall_status(services, expected_status):
    assert compute_overall_status(services=services) == expected_status


@pytest.mark.parametrize(
    "service, expected_status",
    [
        (Mock(spec=RagService), ServiceStatus.OK),
        (None, ServiceStatus.FAIL),
    ],
    ids=["service_is_ready", "service_is_not_ready"]
)
def test_check_rag_service(service, expected_status):
    assert check_rag_service(service=service).status == expected_status


def test_check_vectorstore_service_is_not_ready_returns_unhealthy():
    assert check_vectorstore(rag_service=None).status == ServiceStatus.FAIL


@pytest.mark.parametrize(
    "sources, expected_status, expected_description",
    PARAMS_VECTORSTORE_INDEX_IS_NOT_LOADED,
    ids=["sources_found", "sources_not_found"],
)
def test_check_vectorstore_index_is_not_loaded(
    mocker,
    sources,
    expected_status,
    expected_description,
):
    service = Mock(spec=RagService)
    service.index = None

    mocker.patch(
        "src.api.v1.endpoints.health.checks.get_sources",
        return_value=sources,
    )

    check_result = check_vectorstore(rag_service=service)

    assert check_result.status == expected_status
    assert check_result.description == expected_description


@pytest.mark.parametrize(
    "sources, expected_status, expected_description",
    PARAMS_VECTORSTORE_INDEX_IS_LOADED,
    ids=["sources_found", "sources_not_found"],
)
def test_check_vectorstore_index_is_loaded(
    mocker,
    sources,
    expected_status,
    expected_description,
):
    service = Mock(spec=RagService)
    service.index = Mock()

    mocker.patch(
        "src.api.v1.endpoints.health.checks.get_sources",
        return_value=sources,
    )

    check_result = check_vectorstore(rag_service=service)

    assert check_result.status == expected_status
    assert check_result.description == expected_description


@pytest.mark.parametrize(
    "return_value, expected_status",
    [
        (True, ServiceStatus.OK),
        (False, ServiceStatus.FAIL),
    ],
    ids=["service_is_available", "service_is_unavailable"],
)
def test_check_observer(
    mocker,
    return_value,
    expected_status,
):
    mock_client = Mock()
    mock_client.auth_check.return_value = return_value

    mocker.patch(
        "src.api.v1.endpoints.health.checks.langfuse.get_client",
        return_value=mock_client,
    )

    assert check_observer().status == expected_status


def test_check_ollama_model_service_is_not_ready(mocker):
    mocker.patch(
        "src.api.v1.endpoints.health.checks.get_ollama_model_info",
        side_effect=Exception(),
    )

    assert check_ollama_model("model").status == ServiceStatus.FAIL


@pytest.mark.parametrize(
    "response, expected_status, expected_description",
    PARAMS_CHECK_OLLAMA_MODEL,
    ids=["response_is_empty", "response_is_not_empty"],
)
def test_check_ollama_model(
    mocker,
    response,
    expected_status,
    expected_description,
):
    mocker.patch(
        "src.api.v1.endpoints.health.checks.get_ollama_model_info",
        return_value=response,
    )

    check_result = check_ollama_model(model="model")

    assert check_result.status == expected_status
    assert check_result.description == expected_description


@pytest.mark.parametrize(
    "service, response, expected_status",
    [
        (None, None, ServiceStatus.FAIL),
        (Mock(spec=RagService), HEALTHY_SERVICE, ServiceStatus.OK),
    ],
    ids=["response_is_empty", "response_is_not_empty"],
)
def test_check_generation_llm(
    mocker,
    service,
    response,
    expected_status,
):
    mock = mocker.patch(
        "src.api.v1.endpoints.health.checks.check_ollama_model",
        return_value=response,
    )

    assert check_generation_llm(rag_service=service).status == expected_status

    if service is not None:
        mock.assert_called_once_with(settings.llm.generation.model)


@pytest.mark.parametrize(
    "service, response, expected_status",
    [
        (None, None, ServiceStatus.FAIL),
        (Mock(spec=CacheBackedEmbeddings), HEALTHY_SERVICE, ServiceStatus.OK),
    ],
    ids=["response_is_empty", "response_is_not_empty"],
)
def test_check_generation_embeddings(
    mocker,
    service,
    response,
    expected_status,
):
    mock = mocker.patch(
        "src.api.v1.endpoints.health.checks.check_ollama_model",
        return_value=response,
    )

    assert check_generation_embeddings(
        rag_service=service).status == expected_status

    if service is not None:
        mock.assert_called_once_with(settings.embeddings.generation.model)


@pytest.mark.parametrize(
    "service, response, expected_status",
    [
        (None, None, ServiceStatus.FAIL),
        (Mock(spec=ChatOllama), HEALTHY_SERVICE, ServiceStatus.OK),
    ],
    ids=["response_is_empty", "response_is_not_empty"],
)
def test_check_evaluation_llm(
    mocker,
    service,
    response,
    expected_status,
):
    mock = mocker.patch(
        "src.api.v1.endpoints.health.checks.check_ollama_model",
        return_value=response,
    )

    assert check_evaluation_llm(eval_service=service).status == expected_status

    if service is not None:
        mock.assert_called_once_with(settings.llm.evaluation.model)


def test_check_eval_embeddings_model_is_not_ready():
    assert check_evaluation_embeddings(
        eval_service=None).status == ServiceStatus.FAIL


def test_check_eval_embeddings_service_is_ready_model_info_exists():
    device = "cpu"

    service = EvalService(
        eval_llm=Mock(spec=ChatOllama),
        eval_embeddings=Mock(spec=HuggingFaceEmbeddings)
    )
    service.eval_embeddings._client = Mock(device=device)

    check_result = check_evaluation_embeddings(eval_service=service)

    assert check_result.status == ServiceStatus.OK
    assert check_result.details["device"] == device


def test_check_eval_embeddings_service_is_ready_model_info_not_exists():
    service = Mock(spec=HuggingFaceEmbeddings)

    check_result = check_evaluation_embeddings(eval_service=service)

    assert check_result.status == ServiceStatus.DEGRADED
    assert (
        "warning: model is loaded but details are unavailable:"
        in check_result.description
    )


def test_reranker_service_is_not_ready():
    assert check_reranker(rag_service=None).status == ServiceStatus.FAIL


def test_reranker_service_is_ready_model_info_exists():
    device = "cpu"

    service = Mock(spec=RagService)
    service.reranker = Mock(device=device)

    check_result = check_reranker(rag_service=service)

    assert check_result.status == ServiceStatus.OK
    assert check_result.details["device"] == device


def test_reranker_service_is_ready_model_info_not_exists():
    service = Mock(spec=RagService)
    service.reranker = Mock()

    type(service.reranker).device = PropertyMock(side_effect=Exception())

    check_result = check_reranker(rag_service=service)

    assert check_result.status == ServiceStatus.DEGRADED
    assert (
        "warning: model is loaded but details are unavailable:"
        in check_result.description
    )
