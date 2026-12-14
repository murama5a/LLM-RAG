from dataclasses import asdict

from src.api.v1.dto.health import ServiceCheck
from src.core.enums import ServiceStatus
from src.services.ingestion.schemas import IngestionInfo
from src.services.model_registry.schemas import (
    HuggingfaceInfo,
    ModelRegistryInfo,
    OllamaInfo,
    RerankerInfo,
)
from src.services.vectorstore.schemas import VectorstoreInfo


UNHEALTHY_SERVICE = ServiceCheck(
    type="unhealthy_service",
    version="unhealthy_version",
    status=ServiceStatus.FAIL,
)

DEGRADED_SERVICE = ServiceCheck(
    type="degraded_service",
    version="degraded_version",
    status=ServiceStatus.DEGRADED,
)

HEALTHY_SERVICE = ServiceCheck(
    type="healthy_service",
    version="healthy_version",
    status=ServiceStatus.OK,
)

HEALTHY_OLLAMA_INFO = OllamaInfo(
    model="model",
    family="family",
    parameter_size="14.8B",
    quantization_level="Q4_K_M",
)

HEALTHY_HUGGINGFACE_INFO = HuggingfaceInfo(
    model="model",
    family="family",
    embedding_dimension=1234,
    max_seq_length=4321,
    device="device",
)

HEALTHY_RERANKER_INFO = RerankerInfo(
    model="model",
    details={"key": "value"},
)

INGESTION_INFO_SOURCES_AVAILABLE = IngestionInfo(
    supported_formats=frozenset(["first", "second"]),
    total_available=2,
    available_sources=["available_1", "available_2"],
    skipped_sources=["skipped_1"],
)

INGESTION_INFO_NO_SOURCES_AVAILABLE = IngestionInfo(
    supported_formats=frozenset(["first", "second"]),
    total_available=0,
    available_sources=None,
    skipped_sources=["skipped_1", "skipped_2"],
)

VECTORSTORE_INFO_INDEX_NOT_EXISTS = VectorstoreInfo(
    type="type",
    version="version",
    index_exists=False,
    index_is_loaded=False,
    total_chunks=0,
)

VECTORSTORE_INFO_INDEX_IS_NOT_LOADED = VectorstoreInfo(
    type="type",
    version="version",
    index_exists=True,
    index_is_loaded=False,
    total_chunks=0,
)

VECTORSTORE_INFO_INDEX_IS_LOADED = VectorstoreInfo(
    type="type",
    version="version",
    index_exists=True,
    index_is_loaded=True,
    total_chunks=10,
)

PARAMS_OVERALL_STATUS = [
    ({"a": UNHEALTHY_SERVICE}, ServiceStatus.FAIL),
    ({"a": DEGRADED_SERVICE}, ServiceStatus.DEGRADED),
    ({"a": HEALTHY_SERVICE}, ServiceStatus.OK),
    ({"a": HEALTHY_SERVICE, "b": DEGRADED_SERVICE}, ServiceStatus.DEGRADED),
    ({"a": HEALTHY_SERVICE, "b": UNHEALTHY_SERVICE}, ServiceStatus.FAIL),
    ({"a": DEGRADED_SERVICE, "b": UNHEALTHY_SERVICE}, ServiceStatus.FAIL),
]

IDS_OVERALL_STATUS = [
    "single_unhealthy",
    "single_degraded",
    "single_healthy",
    "healthy_and_degraded",
    "healthy_and_unhealthy",
    "degraded_and_unhealthy",
]

PARAMS_CHECK_MODEL_REGISTRY = [
    (
        ModelRegistryInfo(
            generation_llm=None,
            evaluation_llm=HEALTHY_OLLAMA_INFO,
            generation_embeddings=HEALTHY_OLLAMA_INFO,
            evaluation_embeddings=HEALTHY_HUGGINGFACE_INFO,
            reranker=HEALTHY_RERANKER_INFO,
        ),
        ServiceStatus.DEGRADED,
        "unable to fetch data",
    ),
    (
        ModelRegistryInfo(
            generation_llm=HEALTHY_OLLAMA_INFO,
            evaluation_llm=HEALTHY_OLLAMA_INFO,
            generation_embeddings=HEALTHY_OLLAMA_INFO,
            evaluation_embeddings=HEALTHY_HUGGINGFACE_INFO,
            reranker=HEALTHY_RERANKER_INFO,
        ),
        ServiceStatus.OK,
        asdict(HEALTHY_OLLAMA_INFO),
    ),
]

PARAMS_CHECK_VECTORSTORE = [
    (
        INGESTION_INFO_SOURCES_AVAILABLE,
        VECTORSTORE_INFO_INDEX_NOT_EXISTS,
        ServiceStatus.FAIL,
        "unable to check index state, index not exists",
    ),
    (
        INGESTION_INFO_NO_SOURCES_AVAILABLE,
        VECTORSTORE_INFO_INDEX_IS_NOT_LOADED,
        ServiceStatus.FAIL,
        "index not loaded, sources required to rebuild the index",
    ),
    (
        INGESTION_INFO_SOURCES_AVAILABLE,
        VECTORSTORE_INFO_INDEX_IS_NOT_LOADED,
        ServiceStatus.FAIL,
        "index not loaded, rebuild required",
    ),
    (
        INGESTION_INFO_NO_SOURCES_AVAILABLE,
        VECTORSTORE_INFO_INDEX_IS_LOADED,
        ServiceStatus.DEGRADED,
        (
            "warning: index loaded, "
            "but sources not found, index rebuild is not available"
        )
    ),
    (
        INGESTION_INFO_SOURCES_AVAILABLE,
        VECTORSTORE_INFO_INDEX_IS_LOADED,
        ServiceStatus.OK,
        None,
    ),
]
