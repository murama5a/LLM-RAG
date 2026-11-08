from fastapi import APIRouter, Depends

from src.api.v1.endpoints.index.schemas import IndexRebuildResponse
from src.api.v1.endpoints.schemas import ErrorResponse
from src.core.dependencies import get_rag_service
from src.core.exceptions import ServiceError
from src.services.rag_service import RagService

router = APIRouter(prefix="/index", tags=["index"])


@router.post(
    "/rebuild", 
    responses={
        200: {"model": IndexRebuildResponse},
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }
)
def rebuild_index(rag_service: RagService = Depends(get_rag_service)):
    if rag_service is None:
        raise ServiceError(
            503, 
            "RAG service is not ready: LLM/embeddings are unavailable", 
            "RAG_SERVICE_NOT_READY",
        )  

    rag_service.rebuild_index(True)

    return IndexRebuildResponse(
        status="rebuilt",
        total_chunks=len(rag_service.chunks),
    )
