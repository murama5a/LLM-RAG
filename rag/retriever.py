from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langfuse import get_client, LangfuseSpan
from sentence_transformers import CrossEncoder

from rag import rerank_documents


def retrieve_top_k_results(
        index: FAISS, 
        query: str,
        k: int = 50
) -> list[Document]:
    retriever = index.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)

def retrieve_contexts(
        index: FAISS, 
        reranker: CrossEncoder,
        question: str,
        parent_span: LangfuseSpan | None,
        top_k_retrieve: int = 50, 
        top_k_final: int = 5
)-> tuple[list[Document], list[str]]:
    if parent_span:
        child_span = parent_span.start_observation(
            name="retrieve_contexts", as_type="retriever"
        )
    else:
        child_span = get_client().start_observation(
            name="retrieve_contexts", as_type="retriever"
        )
            
    top_k_results = retrieve_top_k_results(
        index, 
        question, 
        top_k_retrieve
    )

    sorted_results = rerank_documents(
        reranker,
        question, 
        top_k_results, 
        top_k_final
    )

    contexts = [doc.page_content for doc in sorted_results]

    child_span.update(output={
        "num_docs": len(sorted_results),
        "sources": [{
            "document" : Path(doc.metadata.get("source", "unknown")).name,
            "chunk_index": doc.metadata.get("chunk_index"),
            "reranker_score": doc.metadata.get("reranker_score"),
            "relative_score": doc.metadata.get("relative_score"),
            "chunk": f"{doc.page_content[:200]}...", 
        }
        for doc in sorted_results
    ]})
    child_span.end()
        
    return sorted_results, contexts