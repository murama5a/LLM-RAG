from fastapi import APIRouter, Depends

from src.api.v1.dto.health import HealthResponse
from src.api.v1.endpoints.health.checks import (
    check_ingestion_service,
    check_model_registry_service,
    check_observer,
    check_vectorstore,
    compute_overall_status,
)
from src.core.dependencies import (
    get_ingestion_service,
    get_model_registry_service,
    get_vectorstore_service,
)
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.services.vectorstore.service import VectorstoreService

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
)
def health(
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    model_registry_service: ModelRegistryService = Depends(
        get_model_registry_service
    ),
    vectorstore_service: VectorstoreService = Depends(
        get_vectorstore_service
    ),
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
