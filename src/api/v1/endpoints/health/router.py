from fastapi import APIRouter

from src.api.v1.dto.health import HealthResponse
from src.api.v1.endpoints.health.checks import (
    check_ingestion_service,
    check_model_registry_service,
    check_observer,
    check_vectorstore,
    compute_overall_status,
)
from src.core.dependencies import (
    IngestionServiceDep,
    ModelRegistryServiceDep,
    VectorstoreServiceDep,
)

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
)
def health(
    ingestion_service: IngestionServiceDep,
    model_registry_service: ModelRegistryServiceDep,
    vectorstore_service: VectorstoreServiceDep,
):
    services = {
        "ingestion": check_ingestion_service(service=ingestion_service),
        "vectorstore": check_vectorstore(
            vectorstore_service=vectorstore_service,
            ingestion_service=ingestion_service,
        ),
        "model_registry": check_model_registry_service(
            service=model_registry_service
        ),
        "observer": check_observer(),
    }

    return HealthResponse(
        status=compute_overall_status(services),
        version="1.0.0",
        environment="dev",
        services=services,
    )
