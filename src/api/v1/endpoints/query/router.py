from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from langfuse import get_client, observe

from src.api.v1.dto.query import QueryRequest, QueryResponse
from src.api.v1.dto.error import ErrorResponse
from src.api.v1.mapping.query import build_sources
from src.core.settings import settings
from src.core.dependencies import get_eval_buffer, get_rag_service
from src.core.exceptions import ServiceError
from src.services.rag.service import RagService
from src.utils.formatting import format_datetime

router = APIRouter(tags=["query"])


@router.post(
    "/query",
    responses={
        200: {"model": QueryResponse},
        404: {"model": QueryResponse},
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

    rag_data = rag_service.run(
        question=body.question,
        top_k_final=settings.reranking.top_k_final,
        top_k_retrieve=settings.retrieval.top_k_retrieve,
        reasoning=body.reasoning,
        prompt=body.prompt,
    )

    eval_buffer[rag_data.request_id] = {
        "trace_id": observer.get_current_trace_id(),
        "question": body.question,
        "answer": rag_data.answer,
        "contexts": rag_data.contexts,
        "reference": rag_service.reference_map.get(body.question),
    }

    observer.update_current_span(output={
        "answer": rag_data.answer,
        "num_sources": len(rag_data.docs),
    })

    return QueryResponse(
        request_id=rag_data.request_id,
        generated_at=format_datetime(datetime.now(timezone.utc)),
        answer=rag_data.answer,
        sources=build_sources(rag_data.docs),
    )
