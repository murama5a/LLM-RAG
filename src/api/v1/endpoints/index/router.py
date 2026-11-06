from fastapi import APIRouter, Depends
from langchain_ollama import OllamaEmbeddings

from src.api.v1.endpoints.index.schemas import IndexRebuildResponse
from src.api.v1.endpoints.schemas import ErrorResponse
from src.core.dependencies import (
    get_gen_embeddings, 
    get_rag_service,
    get_reference_map,
)
from src.core.exceptions import ServiceError
from src.rag.evaluation import get_or_generate_reference_map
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
def rebuild_index(
    rag_service: RagService = Depends(get_rag_service),
    gen_embeddings: OllamaEmbeddings = Depends(get_gen_embeddings),
    reference_map: dict[str, str] = Depends(get_reference_map),
):
    if rag_service is None:
        raise ServiceError(
            503, 
            "Service is not ready: LLM/embeddings are unavailable", 
            "SERVICE_NOT_READY",
        )  

    try:
        chunks = (
            rag_service.prepare_index_and_get_chunks(gen_embeddings, True)
        )
    except ServiceError:
        raise 
    except ConnectionError:
        raise ServiceError(
            status_code=503,
            detail="Embedding provider is unavailable, try again later",
            code="OLLAMA_UNAVAILABLE",
        )
    
    if len(reference_map) == 0:
        reference_map = get_or_generate_reference_map(
            rag_service.gen_llm, 
            gen_embeddings, 
            chunks,
        )

    return IndexRebuildResponse(
        status="rebuilt",
        total_chunks=len(chunks),
    )
