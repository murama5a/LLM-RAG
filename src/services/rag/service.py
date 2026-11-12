from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from sentence_transformers import CrossEncoder

from src.core.exceptions import BadRequestError, ServiceError
from src.core.paths import paths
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
        self._index: FAISS | None = None
        self._chunks: list[Document] = []
        self.reranker = reranker
        self.gen_llm = gen_llm
        self.gen_embeddings = gen_embeddings
        self.reference_map: dict[str, str] = {}

    @property
    def index(self) -> FAISS | None:
        return self._index

    @property
    def chunks(self) -> list[Document]:
        return self._chunks

    def prepare_index(self,force_rebuild: bool = False):
        if not force_rebuild and index_exists():
            index = FAISS.load_local(
                folder_path=str(paths.service.vectorstore), 
                embeddings=self.gen_embeddings, 
                allow_dangerous_deserialization=True,
            )
        else:
            sources = get_sources(path=paths.data.sources)

            if len(sources) == 0:
                raise BadRequestError(
                    detail="An error occured while trying to build index: "\
                    "no supported sources found",
                    code="NO_SOURCES_FOUND",
                )

            pages = parse_sources(sources=sources);
            chunks = chunk_recursively(
                pages=pages,
                chunk_size=settings.chunking.chunk_size,
                chunk_overlap=settings.chunking.chunk_overlap,
            )
            
            index = build_index(
                chunks=chunks, 
                embeddings=self.gen_embeddings
            )

        self._index = index
        self._chunks = get_index_chunks(index=index)

    def rebuild_index(
        self,
        force_rebuild: bool = False,
    ):
        try:
            self.prepare_index(force_rebuild=force_rebuild)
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
                generator_llm=self.gen_llm,
                generator_embeddings=self.gen_embeddings,
                chunks=self._chunks,
            )

            self.reference_map = reference_map

    def run(
        self,
        question: str,
        top_k_retrieve: int, 
        top_k_final: int,
        prompt: str | None = None,
    ) -> tuple[QueryResponse, list[str]]:
        if self._index is None:
            raise ServiceError(
                status_code=503,
                detail="Index not exists, add sources "
                "(if not any) and rebuild the index",
                code="INDEX_NOT_READY",
            )

        top_k_results = retrieve_top_k_results(
            index=self._index, 
            query=question, 
            k=top_k_retrieve,
        )

        sorted_results = rerank_chunks(
            reranker=self.reranker,
            query=question, 
            chunks=top_k_results, 
            top_k_final=top_k_final,
        )

        active_prompt = prompt or settings.active_prompt
        
        response = generate_answer(
            llm=self.gen_llm, 
            query=question,
            reranked_docs=sorted_results,
            prompt=active_prompt, 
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
            request_id=response.id,
            answer=response.content,
            sources=sources,
        )

        contexts = [doc.page_content for doc in sorted_results]

        return query_response, contexts
