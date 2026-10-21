from fastapi import APIRouter, Request

from schemas.health import HealthResponse

router = APIRouter(
    tags=["health"]
)


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    index = getattr(request.app.state, "index")
    documents = getattr(request.app.state, "documents", [])

    index_loaded = index is not None
    index_chunks = index.index.ntotal if index_loaded else 0

    return HealthResponse(
        status="ok",
        index_loaded=index_loaded,
        documents=len(documents),
        index_chunks=index_chunks
    ) 