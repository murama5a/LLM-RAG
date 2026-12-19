import secrets
from datetime import datetime, timezone

import structlog
from fastapi import APIRouter
from langfuse import get_client, observe

from src.api.v1.dto.query import QueryRequest, QueryResponse
from src.api.v1.dto.error import ErrorResponse
from src.api.v1.mapping.query import build_sources
from src.core.settings import settings
from src.core.dependencies import (
    EvaluationBufferServiceDep,
    RagPipelineDep,
    TestsetServiceDep,
)
from src.core.exceptions import ServiceError
from src.core.locks import operation_lock
from src.utils.formatter import format_datetime

logger = structlog.get_logger(__name__)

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
    rag_pipeline: RagPipelineDep,
    testset_service: TestsetServiceDep,
    evaluation_buffer: EvaluationBufferServiceDep,
):
    if rag_pipeline is None:
        raise ServiceError(
            503,
            "Rag pipeline is not ready",
            "RAG_PIPELINE_NOT_READY",
        )

    try:
        observer = get_client()
        observer.update_current_span(input=body.question)
    except ConnectionError as error:
        logger.warning(
            "langfuse.unavailable",
            outcome="failure",
            reason=type(error).__name__,
            detail=str(error),
        )

        observer = None

    with operation_lock:
        rag_data = rag_pipeline.run(
            question=body.question,
            top_k_final=settings.reranking.top_k_final,
            top_k_retrieve=settings.retrieval.top_k_retrieve,
            reasoning=body.reasoning,
            prompt=body.prompt,
        )

    evaluation_buffer.put(
        key=rag_data.request_id,
        value={
            "trace_id": (
                observer.get_current_trace_id()
                if observer is not None
                else secrets.token_hex(16)
            ),
            "question": body.question,
            "answer": rag_data.answer,
            "contexts": rag_data.contexts,
            "reference": testset_service.reference_map.get(body.question),
        },
    )

    if observer is not None:
        observer.update_current_span(
            output={
                "answer": rag_data.answer,
                "num_sources": len(rag_data.docs),
            },
        )

    return QueryResponse(
        request_id=rag_data.request_id,
        generated_at=format_datetime(datetime.now(timezone.utc)),
        answer=rag_data.answer,
        timings=rag_data.timings,
        chunk_relevancy=rag_data.chunk_relevancy,
        sources=build_sources(rag_data.docs),
    )
