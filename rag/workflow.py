from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from langfuse import get_client, observe
from sentence_transformers import CrossEncoder

from config.settings import settings
from rag import (
    build_index,
    get_index_chunks,
    get_sources,
    generate_answer,
    index_exists,
    load_documents,
    NomicOllamaEmbeddings, 
    rerank_documents, 
    retrieve_top_k_results,
    split_documents
)


def prepare_index(
    embeddings: NomicOllamaEmbeddings,
    force_rebuild: bool = False
) -> tuple[list[Document], FAISS]:
    if not force_rebuild and index_exists():
        index = FAISS.load_local(
            str(settings.vectorstore_dir), 
            embeddings, 
            allow_dangerous_deserialization=True
        )
    else:
        sources = get_sources(settings.docs_dir)
        if(len(sources) == 0):
            raise ValueError(
                "An error occured while trying to build index: "
                "no supported sources found")

        documents = load_documents(sources);
        chunks = split_documents(documents)

        index = build_index(chunks, embeddings)

    chunks = get_index_chunks(index)

    return chunks, index

@observe(capture_input=False, capture_output=False)
def generation_workflow(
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
