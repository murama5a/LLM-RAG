from fastapi import APIRouter, Request

from src.api.v1.endpoints.index.schemas import IndexRebuildResponse
from src.api.v1.endpoints.schemas import ErrorResponse
from src.core.exceptions import ServiceError
from src.rag.evaluation import get_or_generate_reference_map

router = APIRouter(prefix="/index", tags=["index"])


@router.post(
    "/rebuild", 
    responses={
        200: {"model": IndexRebuildResponse},
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }
)
def rebuild_index(request: Request):
    if request.app.state.rag_service is None:
        raise ServiceError(
            503, 
            "Service is not ready: LLM/embeddings unavailable", 
            "SERVICE_NOT_READY",
        )  

    try:
        chunks = (
            request.app.state.rag_service.prepare_index_and_get_chunks(
                request.app.state.gen_embeddings, 
                True,
            )
        )
    except ServiceError:
        raise 
    except ConnectionError:
        raise ServiceError(
            status_code=503,
            detail="Embedding provider is unavailable, try again later",
            code="OLLAMA_UNAVAILABLE",
        )
    
    if len(request.app.state.reference_map) == 0:
        request.app.state.reference_map = get_or_generate_reference_map(
            request.app.state.gen_llm, 
            request.app.state.gen_embeddings, 
            chunks,
        )

    return IndexRebuildResponse(
        status="rebuilt",
        total_chunks=len(chunks),
    )
