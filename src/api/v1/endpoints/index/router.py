from fastapi import APIRouter

from src.api.v1.dto.index import IndexRebuildRequest, IndexRebuildResponse
from src.api.v1.dto.error import ErrorResponse
from src.core.dependencies import VectorstoreServiceDep
from src.core.locks import operation_lock
from src.core.settings import settings

router = APIRouter(prefix="/index", tags=["index"])


@router.post(
    "/rebuild",
    responses={
        200: {"model": IndexRebuildResponse},
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def rebuild_index(
    body: IndexRebuildRequest,
    vectorstore_service: VectorstoreServiceDep,
):
    chunk_size = body.chunk_size or settings.chunking.chunk_size
    chunk_overlap = body.chunk_overlap or settings.chunking.chunk_overlap

    with operation_lock:
        vectorstore_data = vectorstore_service.build_index(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=body.batch_size,
        )

    ingestion_data = vectorstore_data.ingestion_data

    return IndexRebuildResponse(
        status="rebuilt",
        total_chunks=vectorstore_service.info().total_chunks,
        total_pages_loaded=ingestion_data.total_pages,
        loaded_sources=(
            ingestion_data.sources_info
            if ingestion_data
            else None
        ),
        failed_sources=(
            ingestion_data.failed_sources_info if ingestion_data else None
        ),

    ).model_dump(exclude_none=True)
