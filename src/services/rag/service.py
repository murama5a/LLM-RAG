from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from sentence_transformers import CrossEncoder

from src.core.exceptions import BadRequestError, ServiceError
from src.core.settings import settings
from src.evaluation.testset import get_or_generate_reference_map
from src.models.generator import generate_answer
from src.rag.ingestion import chunk_recursively, get_sources, parse_sources 
from src.rag.reranking import rerank_chunks
from src.rag.retrieval import retrieve_top_k_results
from src.rag.vectorstore import build_index, get_index_chunks, index_exists
from src.services.rag.schemas import QueryResponse, Source


class RagService:
    def __init__(
        self, 
        reranker: CrossEncoder,
        gen_llm: ChatOllama,
        gen_embeddings: OllamaEmbeddings,
    ):
        self._index: Optional[FAISS] = None
        self._chunks: list[Document] = []
        self.reranker = reranker
        self.gen_llm = gen_llm
        self.gen_embeddings = gen_embeddings
        self.reference_map: dict[str, str] = {}

    @property
    def index(self) -> Optional[FAISS]:
        return self._index

    @property
    def chunks(self) -> list[Document]:
        return self._chunks

    def prepare_index(self,force_rebuild: bool = False):
        if not force_rebuild and index_exists():
            index = FAISS.load_local(
                str(settings.vectorstore_dir), 
                self.gen_embeddings, 
                allow_dangerous_deserialization=True,
            )
        else:
            sources = get_sources(settings.data_dir)
            if len(sources) == 0:
                raise BadRequestError(
                    detail="An error occured while trying to build index: "\
                    "no supported sources found",
                    code="NO_SOURCES_FOUND",
                )

            pages = parse_sources(sources);
            chunks = chunk_recursively(pages)
            
            index = build_index(chunks, self.gen_embeddings)

        self._index = index
        self._chunks = get_index_chunks(index)

    def rebuild_index(
        self,
        force_rebuild: bool = False,
    ):
        try:
            self.prepare_index(force_rebuild)
        except ServiceError:
            raise 
        except ConnectionError:
            raise ServiceError(
                status_code=503,
                detail="Embedding provider is unavailable, try again later",
                code="OLLAMA_UNAVAILABLE",
            )

        if not self.reference_map:
            reference_map = get_or_generate_reference_map(
                self.gen_llm,
                self.gen_embeddings,
                self._chunks,
            )

            self.reference_map = reference_map

    def run(
        self,
        question: str,
        top_k_retrieve: int = 50, 
        top_k_final: int = 5,
    ) -> tuple[QueryResponse, list[str]]:
        if self._index is None:
            raise ServiceError(
                status_code=503,
                detail="Index not exists, add sources "
                "(if not any) and rebuild the index",
                code="INDEX_NOT_READY",
            )

        top_k_results = retrieve_top_k_results(
            self._index, 
            question, 
            top_k_retrieve,
        )

        sorted_results = rerank_chunks(
            self.reranker,
            question, 
            top_k_results, 
            top_k_final,
        )
        
        response = generate_answer(
            self.gen_llm, 
            question, 
            sorted_results,
        )

        sources = [
            Source(
                document=Path(doc.metadata.get("source", "unknown")).name,
                page_number=str(doc.metadata.get("page_label", 0)),
                chunk_index=doc.metadata.get("chunk_index"),
                reranker_score=doc.metadata.get("reranker_score"),
                relative_score=doc.metadata.get("relative_score"),
                chunk=f"{doc.page_content[:500]}...", 
            )
            for doc in sorted_results
        ]

        query_response = QueryResponse(
            request_id=str(response.id)[8:],
            answer=response.content,
            sources=sources,
        )

        contexts = [doc.page_content for doc in sorted_results]

        return query_response, contexts
