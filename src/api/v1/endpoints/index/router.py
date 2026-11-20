from fastapi import APIRouter, Depends

from src.api.v1.dto.index import IndexRebuildRequest, IndexRebuildResponse
from src.api.v1.dto.error import ErrorResponse
from src.core.dependencies import get_rag_service
from src.core.settings import settings
from src.core.exceptions import ServiceError
from src.models.embeddings import create_gen_embeddings
from src.services.rag.service import RagService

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
    body: IndexRebuildRequest,
    rag_service: RagService = Depends(get_rag_service)
):
    if rag_service is None:
        raise ServiceError(
            503,
            "RAG service is not ready: LLM/embeddings are unavailable",
            "RAG_SERVICE_NOT_READY",
        )

    embeddings = (
        create_gen_embeddings(batch_size=body.batch_size)
        if body.batch_size is not None
        else None
    )

    chunk_size = body.chunk_size or settings.chunking.chunk_size
    chunk_overlap = body.chunk_overlap or settings.chunking.chunk_overlap

    rag_service.rebuild_index(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        gen_embeddings=embeddings,
        force_rebuild=True,
    )

    return IndexRebuildResponse(
        status="rebuilt",
        total_chunks=len(rag_service.chunks),
    )
