from pathlib import Path

from fastapi import APIRouter, Depends
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder

from deps import get_gen_llm, get_index, get_reranker 
from rag import generate_answer, retrieve_contexts 
from schemas.query import QueryRequest, QueryResponse, Source

router = APIRouter(
    tags=["query"]
)


@router.post("/query", response_model=QueryResponse)
def query(
    body: QueryRequest,
    index: FAISS = Depends(get_index),
    reranker: CrossEncoder = Depends(get_reranker),
    gen_llm: ChatOllama = Depends(get_gen_llm)
):
    sorted_results, _ = retrieve_contexts(index, reranker, body.question)

    response = generate_answer(gen_llm, body.question, sorted_results)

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
        request_id=str(response.id)[8:],
        answer=response.content,
        sources=sources
    )