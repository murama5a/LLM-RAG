from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langfuse import get_client, observe
from sentence_transformers import CrossEncoder

from rag import generate_answer, rerank_documents, retrieve_top_k_results

@observe(capture_input=False, capture_output=False)
def rag_pipeline(
        index: FAISS,
        reranker: CrossEncoder,
        gen_llm: ChatOllama, 
        question: str,
        top_k_retrieve: int = 50, 
        top_k_final: int = 5
    ) -> tuple[list[Document], AIMessage]:
    observer = get_client()
    observer.update_current_span(input=question)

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

    response = generate_answer(gen_llm, question, sorted_results)

    observer.update_current_span(output={
        "answer": response.content,
        "num_sources": len(sorted_results)
    })

    return sorted_results, response
