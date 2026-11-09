from fastapi import APIRouter, Depends
from langfuse import get_client, observe

from src.api.v1.dto.query import QueryRequest
from src.api.v1.dto.error import ErrorResponse
from src.core.dependencies import get_eval_buffer, get_rag_service
from src.core.exceptions import ServiceError
from src.services.rag.schemas import QueryResponse
from src.services.rag.service import RagService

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
    
    response, contexts = rag_service.run(body.question)

    eval_buffer[response.request_id] = {
        "trace_id": observer.get_current_trace_id(),
        "question": body.question,
        "answer": response.answer,
        "contexts": contexts,
        "reference": rag_service.reference_map.get(body.question),
    }

    observer.update_current_span(output={
        "answer": response.answer,
        "num_sources": len(contexts),
    })

    return response
