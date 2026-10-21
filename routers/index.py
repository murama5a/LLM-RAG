from fastapi import APIRouter, Request

from rag import prepare_index
from schemas.index import IndexRebuildResponse

router = APIRouter(
    prefix="/index", 
    tags=["index"]
)


@router.post("/rebuild", response_model=IndexRebuildResponse)
def rebuild_index(request: Request):
    chunks, index = prepare_index(
        request.app.state.documents, 
        request.app.state.gen_embeddings, 
        True
    )

    request.app.state.index = index
    request.app.state.chunks = chunks
    
    return IndexRebuildResponse(
        status="rebuilt",
        total_chunks=index.index.ntotal
    )