from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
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
        top_k_retrieve: int = 50, 
        top_k_final: int = 5
)-> tuple[list[Document], list[str]]:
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

    return sorted_results, contexts