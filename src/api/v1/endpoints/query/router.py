from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from langfuse import get_client, observe

from src.api.v1.dto.query import QueryRequest, QueryResponse
from src.api.v1.dto.error import ErrorResponse
from src.api.v1.mapping.query import build_sources
from src.core.settings import settings
from src.core.dependencies import (
    get_evaluation_buffer_service,
    get_rag_pipeline,
    get_testset_service,
)
from src.core.exceptions import ServiceError
from src.pipelines.rag.service import RagPipeline
from src.services.evaluation_buffer.service import EvaluationBufferService
from src.services.testset.service import TestsetService
from src.utils.formatter import format_datetime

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
    rag_pipeline: RagPipeline = Depends(get_rag_pipeline),
    testset_service: TestsetService = Depends(get_testset_service),
    evaluation_buffer: EvaluationBufferService = Depends(
        get_evaluation_buffer_service
    ),
):
    if rag_pipeline is None:
        raise ServiceError(
            503,
            "Rag pipeline is not ready",
            "RAG_PIPELINE_NOT_READY",
        )

    observer = get_client()
    observer.update_current_span(input=body.question)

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
            "trace_id": observer.get_current_trace_id(),
            "question": body.question,
            "answer": rag_data.answer,
            "contexts": rag_data.contexts,
            "reference": testset_service.reference_map.get(body.question),
        })

    observer.update_current_span(output={
        "answer": rag_data.answer,
        "num_sources": len(rag_data.docs),
    })

    return QueryResponse(
        request_id=rag_data.request_id,
        generated_at=format_datetime(datetime.now(timezone.utc)),
        answer=rag_data.answer,
        timings=rag_data.timings,
        chunks_relevancy=rag_data.chunks_relevancy,
        sources=build_sources(rag_data.docs),
    )
