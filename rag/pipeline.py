from __future__ import annotations
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from rag.embeddings import NomicOllamaEmbeddings
from rag.chunker import split_documents
from rag.vectorstore import build_index
from rag.retriever import retrieve_top_k_results, rerank_documents

def prepare_index(
        documents: list[Document], 
        embeddings: NomicOllamaEmbeddings,
        force_rebuild: bool = False
) -> tuple[list[Document], FAISS]:
    chunks = split_documents(documents)
    return chunks, build_index(chunks, embeddings, force_rebuild)

def retrieve_contexts(
        index: FAISS, 
        reranker: CrossEncoder,
        question: str, 
        top_k_retrieve=50, 
        top_k_final=5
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