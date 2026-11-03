from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder

from src.core.exceptions import BadRequestError, ServiceError
from src.core.settings import settings
from src.llm.generator import generate_answer
from src.rag.embeddings import NomicOllamaEmbeddings
from src.rag.ingestion import chunk_recursively, get_sources, parse_sources 
from src.rag.reranking import rerank_chunks
from src.rag.retrieval import retrieve_top_k_results
from src.rag.vectorstore import build_index, get_index_chunks, index_exists


class RagService:
    def __init__(
        self, 
        reranker: CrossEncoder,
        gen_llm: ChatOllama,
    ):
        self._index: Optional[FAISS] = None
        self.reranker = reranker
        self.gen_llm = gen_llm

    @property
    def index(self) -> Optional[FAISS]:
        return self._index

    def prepare_index_and_get_chunks(
        self,
        embeddings: NomicOllamaEmbeddings,
        force_rebuild: bool = False,
    ) -> list[Document]:
        if not force_rebuild and index_exists():
            index = FAISS.load_local(
                str(settings.vectorstore_dir), 
                embeddings, 
                allow_dangerous_deserialization=True,
            )
        else:
            sources = get_sources(settings.data_dir)
            if(len(sources) == 0):
                raise BadRequestError(
                    detail="An error occured while trying to build index: "\
                    "no supported sources found",
                    code="NO_SOURCES_FOUND",
                )

            pages = parse_sources(sources);
            chunks = chunk_recursively(pages)

            index = build_index(chunks, embeddings)

        self._index = index

        return get_index_chunks(index)

    def run(
        self,
        question: str,
        top_k_retrieve: int = 50, 
        top_k_final: int = 5,
    ) -> tuple[list[Document], AIMessage]:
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

        return sorted_results, response
