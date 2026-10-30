from fastapi import APIRouter, Request

from .schemas import HealthResponse, ServiceStatus
from .checks import check_observer, check_vectorstore

router = APIRouter(tags=["health"])


@router.get(
    "/health", 
    response_model=HealthResponse, 
    response_model_exclude_none=True,
)
def health(request: Request):
    return HealthResponse(
        status=ServiceStatus.OK,
        version="1.0.0",
        environment="dev",
        services={
            "vectorstore" : check_vectorstore(request),
            "observer": check_observer()
        },
    ) 