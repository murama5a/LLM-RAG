from pathlib import Path

from fastapi import APIRouter, Depends
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langfuse import get_client
from pandas import DataFrame
from sentence_transformers import CrossEncoder

from deps import (
    get_eval_buffer, 
    get_gen_llm, 
    get_index, 
    get_reranker, 
    get_reference_map
)
from rag import generation_workflow
from schemas.query import QueryRequest, QueryResponse, Source

router = APIRouter(
    tags=["query"]
)


@router.post("/query", response_model=QueryResponse)
def query(
    body: QueryRequest,
    index: FAISS = Depends(get_index),
    reranker: CrossEncoder = Depends(get_reranker),
    gen_llm: ChatOllama = Depends(get_gen_llm),
    eval_buffer: dict[str, dict] = Depends(get_eval_buffer),
    reference_map: DataFrame = Depends(get_reference_map),
):
    observer = get_client()

    sorted_results, response = generation_workflow(
        index, 
        reranker,
        gen_llm, 
        body.question
    )

    request_id = str(response.id)[8:]

    eval_buffer[request_id] = {
        "trace_id": observer.get_current_trace_id(),
        "question": body.question,
        "response": response.content,
        "contexts": [doc.page_content for doc in sorted_results],
        "reference": reference_map.get(body.question)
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

    return QueryResponse(
        request_id=request_id,
        answer=response.content,
        sources=sources
    )