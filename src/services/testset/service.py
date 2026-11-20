from pathlib import Path

from langchain_core.documents import Document
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_ollama import ChatOllama
from src.evaluation.testset import generate_reference_map


class TestsetService:
    def __init__(
        self,
        gen_llm: ChatOllama,
        gen_embeddings: CacheBackedEmbeddings,
        chunks: list[Document] | None = None
    ):
        self._chunks = chunks
        self._gen_llm = gen_llm
        self._gen_embeddings = gen_embeddings

    def generate_testset(
        self,
        path: str | Path,
        chunks_range: int | None,
        testset_size: int | None,
        gen_embeddings: CacheBackedEmbeddings | None = None,
    ):
        embeddings = gen_embeddings or self._gen_embeddings

        generate_reference_map(
            generator_llm=self._gen_llm,
            generator_embeddings=embeddings,
            path=path,
            chunks=self._chunks or [],
            chunks_range=chunks_range,
            testset_size=testset_size,
        )
