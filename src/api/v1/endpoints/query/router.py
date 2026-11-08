from pathlib import Path

from fastapi import APIRouter, Depends
from langfuse import get_client, observe

from src.api.v1.endpoints.query.schemas import (
    QueryRequest, 
    QueryResponse, 
    Source,
)
from src.api.v1.endpoints.schemas import ErrorResponse
from src.core.dependencies import (
    get_eval_buffer, 
    get_rag_service,
)
from src.core.exceptions import ServiceError
from src.services.rag_service import RagService

router = APIRouter(tags=["query"])


@router.post(
    "/query", 
    responses={
        200: {"model": QueryResponse},
        503: {"model": ErrorResponse},
    }
)
@observe(capture_input=False, capture_output=False)
def query(
    body: QueryRequest,
    rag_service: RagService = Depends(get_rag_service),
    eval_buffer: dict[str, dict] = Depends(get_eval_buffer),
):
    if rag_service is None:
        raise ServiceError(
            503, 
            "RAG service is not ready: LLM/embeddings are unavailable", 
            "RAG_SERVICE_NOT_READY",
        )    
    
    observer = get_client()
    observer.update_current_span(input=body.question)
    
    sorted_results, response = rag_service.run(body.question)

    request_id = str(response.id)[8:]
    
    eval_buffer[request_id] = {
        "trace_id": observer.get_current_trace_id(),
        "question": body.question,
        "response": response.content,
        "contexts": [doc.page_content for doc in sorted_results],
        "reference": rag_service.reference_map.get(body.question),
    }

    sources = [
        Source(
            document=Path(doc.metadata.get("source", "unknown")).name,
            page_number=int(doc.metadata.get("page_label", 0)),
            chunk_index=doc.metadata.get("chunk_index"),
            reranker_score=doc.metadata.get("reranker_score"),
            relative_score=doc.metadata.get("relative_score"),
            chunk=f"{doc.page_content[:500]}...", 
        )
        for doc in sorted_results
    ]

    observer.update_current_span(output={
        "answer": response.content,
        "num_sources": len(sorted_results),
    })

    return QueryResponse(
        request_id=request_id,
        answer=response.content,
        sources=sources,
    )
