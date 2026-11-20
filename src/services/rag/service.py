import uuid

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder

from src.core.exceptions import BadRequestError, ServiceError
from src.core.paths import paths
from src.core.settings import settings
from src.models.generator import generate_answer
from src.rag.ingestion import chunk_recursively, get_sources, parse_sources
from src.rag.reranking import rerank_chunks
from src.rag.retrieval import retrieve_top_k_results
from src.rag.vectorstore import build_index, get_index_chunks, index_exists
from src.services.rag.schemas import RagData


class RagService:
    def __init__(
        self,
        reranker: CrossEncoder,
        gen_llm: ChatOllama,
        gen_embeddings: CacheBackedEmbeddings,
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

    def prepare_index(
        self,
        chunk_size: int,
        chunk_overlap: int,
        gen_embeddings: CacheBackedEmbeddings | None = None,
        force_rebuild: bool = False
    ):
        embeddings = gen_embeddings or self.gen_embeddings

        if not force_rebuild and index_exists():
            index = FAISS.load_local(
                folder_path=str(paths.service.vectorstore),
                embeddings=embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            sources = get_sources(path=paths.data.sources)

            if len(sources) == 0:
                raise BadRequestError(
                    detail="An error occured while trying to build index: "
                    "no supported sources found",
                    code="NO_SOURCES_FOUND",
                )

            pages = parse_sources(sources=sources)

            chunks = chunk_recursively(
                pages=pages,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            index = build_index(
                chunks=chunks,
                embeddings=embeddings,
            )

        self._index = index
        self._chunks = get_index_chunks(index=index)

    def rebuild_index(
        self,
        chunk_size: int,
        chunk_overlap: int,
        gen_embeddings: CacheBackedEmbeddings | None = None,
        force_rebuild: bool = False,
    ):
        embeddings = gen_embeddings or self.gen_embeddings

        try:
            self.prepare_index(
                gen_embeddings=embeddings,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                force_rebuild=force_rebuild
            )
        except ServiceError:
            raise
        except ConnectionError:
            raise ServiceError(
                status_code=503,
                detail="Embedding provider is unavailable, try again later",
                code="OLLAMA_UNAVAILABLE",
            )

    def run(
        self,
        question: str,
        top_k_retrieve: int,
        top_k_final: int,
        reasoning: bool | None = None,
        prompt: str | None = None,
    ) -> RagData:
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
            reasoning=reasoning,
        )

        return RagData(
            request_id=response.id or f"lc_run--{uuid.uuid4()}-0",
            answer=str(response.content),
            contexts=[doc.page_content for doc in sorted_results],
            docs=sorted_results,
        )
