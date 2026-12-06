import pytest
from dataclasses import asdict
from unittest.mock import Mock

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder

from src.api.v1.dto.health import ServiceStatus
from src.api.v1.endpoints.health.checks import (
    check_ingestion_service,
    check_model_registry_service,
    check_observer,
    check_vectorstore,
    compute_overall_status,
)
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.services.vectorstore.service import VectorstoreService
from test.unit.api.v1.endpoints.health.test_data import (
    IDS_OVERALL_STATUS,
    INGESTION_INFO_NO_SOURCES_AVAILABLE,
    INGESTION_INFO_SOURCES_AVAILABLE,
    PARAMS_CHECK_MODEL_REGISTRY,
    PARAMS_CHECK_VECTORSTORE,
    PARAMS_OVERALL_STATUS,
)


@pytest.mark.parametrize(
    "services, expected_status",
    PARAMS_OVERALL_STATUS,
    ids=IDS_OVERALL_STATUS,
)
def test_compute_overall_status(services, expected_status):
    assert compute_overall_status(services=services) == expected_status


@pytest.mark.parametrize(
    "ingestion_info",
    [
        INGESTION_INFO_NO_SOURCES_AVAILABLE,
        INGESTION_INFO_SOURCES_AVAILABLE,
    ],
    ids=["no_sources_available", "sources_available"],
)
def test_check_ingestion_service(ingestion_info, mocker):
    mocker.patch.object(
        IngestionService,
        "info",
        return_value=ingestion_info
    )

    service = IngestionService()

    result = check_ingestion_service(service=service)

    assert result.type == "service"
    assert result.status == ServiceStatus.OK

    assert result.details.get("supported_formats") == (
        ingestion_info.supported_formats
    )
    assert result.details.get("total_available") == (
        ingestion_info.total_available
    )
    assert result.details.get("available_sources") == (
        ingestion_info.available_sources
    )
    assert result.details.get("skipped_sources") == (
        ingestion_info.skipped_sources
    )


@pytest.mark.parametrize(
    "model_registry_info, expected_status, expected_details",
    PARAMS_CHECK_MODEL_REGISTRY,
    ids=["degraded_service", "healthy_service"],
)
def test_check_model_registry_service(
    model_registry_info,
    expected_status,
    expected_details,
    mocker,
):
    mocker.patch.object(
        ModelRegistryService,
        "_get_available_ollama_models",
        return_value=["first", "second", "third"]
    )

    mocker.patch.object(
        ModelRegistryService,
        "_get_generation_llm",
        return_value=Mock(spec=ChatOllama)
    )

    mocker.patch.object(
        ModelRegistryService,
        "_get_evaluation_llm",
        return_value=Mock(spec=ChatOllama)
    )

    mocker.patch.object(
        ModelRegistryService,
        "_get_generation_embeddings",
        return_value=Mock(spec=CacheBackedEmbeddings)
    )

    mocker.patch.object(
        ModelRegistryService,
        "_get_evaluation_embeddings",
        return_value=Mock(spec=HuggingFaceEmbeddings)
    )

    mocker.patch.object(
        ModelRegistryService,
        "_get_reranker",
        return_value=Mock(spec=CrossEncoder)
    )

    mocker.patch.object(
        ModelRegistryService,
        "info",
        return_value=model_registry_info
    )

    service = ModelRegistryService()

    result = check_model_registry_service(service=service)

    assert result.type == "service"
    assert result.status == expected_status

    assert result.details.get("generation_llm") == expected_details
    assert result.details.get("evaluation_llm") == (
        asdict(model_registry_info.evaluation_llm)
    )
    assert result.details.get("generation_embeddings") == (
        asdict(model_registry_info.generation_embeddings)
    )
    assert result.details.get("evaluation_embeddings") == (
        asdict(model_registry_info.evaluation_embeddings)
    )
    assert result.details.get("reranker") == (
        asdict(model_registry_info.reranker)
    )


@pytest.mark.parametrize(
    "ingestion_info, vectorstore_info, expected_status, expected_description",
    PARAMS_CHECK_VECTORSTORE,
    ids=[
        "index_not_exists",
        "index_not_loaded_no_sources_available",
        "index_not_loaded_sources_are_available",
        "index_loaded_no_sources_available",
        "index_loaded_sources_are_available",
    ],
)
def test_check_vectorstore(
    ingestion_info,
    vectorstore_info,
    expected_status,
    expected_description,
    mocker,
):
    mocker.patch.object(
        IngestionService,
        "info",
        return_value=ingestion_info
    )

    mocker.patch.object(
        VectorstoreService,
        "info",
        return_value=vectorstore_info
    )

    ingestion = IngestionService()

    vectorstore = VectorstoreService(
        ingestion_service=ingestion,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    result = check_vectorstore(
        vectorstore_service=vectorstore,
        ingestion_service=ingestion,
    )

    assert result.type == vectorstore_info.type
    assert result.status == expected_status
    assert result.description == expected_description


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
        return_value=mock_client
    )

    assert check_observer().status == expected_status


def test_check_observer_auth_check_fails(mocker):
    mock_client = Mock()
    mock_client.auth_check.side_effect = Exception()

    mocker.patch(
        "src.api.v1.endpoints.health.checks.langfuse.get_client",
        return_value=mock_client
    )

    assert check_observer().status == ServiceStatus.FAIL
