import time
from pathlib import Path

import structlog
from langchain_core.documents import Document
from langfuse import observe, get_client

from src.core.exceptions import ServiceError
from src.services.model_registry.service import ModelRegistryService
from src.services.retrieval.schemas import RetrievalData
from src.services.vectorstore.service import VectorstoreService

logger = structlog.get_logger(__name__)


class RetrievalService:
    def __init__(
        self,
        vectorstore_service: VectorstoreService,
        model_registry_service: ModelRegistryService,
    ):
        self.vectorstore_service: VectorstoreService = vectorstore_service
        self.model_registry_service = model_registry_service

    @observe(
        as_type="retriever",
        capture_input=False,
        capture_output=False,
    )
    def _retrieve_top_k_results(
        self,
        query: str,
        k_retrieved: int,
    ) -> list[Document]:
        index = self.vectorstore_service.index

        try:
            observer = get_client()
            observer.update_current_span(input=query)
        except ConnectionError as error:
            logger.warning(
                "langfuse.unavailable",
                outcome="failure",
                reason=type(error).__name__,
                detail=str(error),
            )

            observer = None

        retriever = index.as_retriever(
            search_kwargs={"k": k_retrieved}
        )

        top_k_results = retriever.invoke(query)

        output_data = [
            {
                "document": Path(doc.metadata.get("source", "unknown")).name,
                "page_number": str(doc.metadata.get("page_label", 0)),
                "chunk_index": doc.metadata.get("chunk_index"),
                "chunk": f"{doc.page_content[:200]}...",
            }
            for doc in top_k_results
        ]

        if observer is not None:
            observer.update_current_span(output=output_data)

        return top_k_results

    def _rerank_chunks(
        self,
        query: str,
        chunks: list[Document],
        top_k_reranked: int,
    ) -> list[Document]:
        if not chunks:
            return []

        pairs = [(query, chunk.page_content) for chunk in chunks]

        reranker = self.model_registry_service.reranker

        if reranker is None:
            raise ServiceError(
                503,
                "cross-encoder is unavailable",
                "CROSS_ENCODER_NOT_READY",
            )

        scores = reranker.predict(pairs)
        max_score = max(abs(scores))

        for i, chunk in enumerate(chunks):
            chunk.metadata["reranker_score"] = round(float(scores[i]), 4)
            chunk.metadata["relative_score"] = (
                round(float(scores[i]/max_score), 4)
                if max_score > 0
                else float('nan')
            )

        ranked_chunks = sorted(
            zip(chunks, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return [chunk for chunk, _ in ranked_chunks[:top_k_reranked]]

    def retrieve_top_k_reranked_chunks(
        self,
        query: str,
        k_retrieved: int,
        top_k_reranked: int,
    ) -> RetrievalData:
        start = time.perf_counter()

        try:
            top_k_results = self._retrieve_top_k_results(
                query=query,
                k_retrieved=k_retrieved,
            )

            retrieval_ms = round((time.perf_counter() - start) * 1000)
        except ConnectionError:
            raise ServiceError(
                status_code=503,
                detail="generation LLM/embeddings provider is unavailable",
                code="OLLAMA_UNAVAILABLE",
            )

        start = time.perf_counter()

        reranked_docs = self._rerank_chunks(
            query=query,
            chunks=top_k_results,
            top_k_reranked=top_k_reranked,
        )

        reranking_ms = round((time.perf_counter() - start) * 1000)

        return RetrievalData(
            docs=reranked_docs,
            retrieval_ms=retrieval_ms,
            reranking_ms=reranking_ms,
            total_ms=retrieval_ms + reranking_ms,
        )
