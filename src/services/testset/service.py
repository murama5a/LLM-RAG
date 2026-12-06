import logging
from pathlib import Path
from typing import Any, cast

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from ragas.cache import DiskCacheBackend
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import Testset, TestsetGenerator

from src.core.exceptions import BadRequestError, ServiceError
from src.core.paths import paths
from src.core.settings import settings
from src.services.model_registry.service import ModelRegistryService
from src.services.testset.utils import build_reference_map, load_reference_map
from src.services.vectorstore.service import VectorstoreService

logger = logging.getLogger(__name__)


class TestsetService:
    def __init__(
        self,
        model_registry_service: ModelRegistryService,
        vectorstore_service: VectorstoreService,
    ):
        self.model_registry_service = model_registry_service
        self.vectorstore_service = vectorstore_service
        self.reference_map: dict[str, str] = {}

        try:
            reference_map = load_reference_map(
                path=settings.active_testset
            )

            self.reference_map = reference_map
        except Exception as error:
            logger.error("Failed to initialize reference map: %s", error)

    def _build_ragas_generator(
        self,
        generator_llm: ChatOllama,
        generator_embeddings: CacheBackedEmbeddings,
    ) -> TestsetGenerator:
        cache = DiskCacheBackend(cache_dir=str(paths.cache.ragas))

        wrapped_llm = LangchainLLMWrapper(generator_llm, cache=cache)
        wrapped_embedding_model = LangchainEmbeddingsWrapper(
            generator_embeddings,
            cache=cache,
        )

        return TestsetGenerator(
            llm=wrapped_llm,
            embedding_model=wrapped_embedding_model,
        )

    def _run_generator(
        self,
        generator: TestsetGenerator,
        chunks: list[Document],
        testset_size: int,
    ) -> Testset:
        try:
            logger.info("Generating testset...")

            testset = cast(
                Testset,
                generator.generate_with_chunks(
                    chunks=chunks,
                    testset_size=testset_size,
                )
            )
        except ConnectionError:
            raise ServiceError(
                503,
                "LLM/embeddings provider is unavailable",
                "OLLAMA_UNAVAILABLE",
            )
        except Exception as error:
            logger.warning("Failed to generate testset: %s", str(error))

            raise BadRequestError(
                detail="Testset not created, try with another parameters",
                code="TESTSET_NOT_CREATED",
            )

        return testset

    def _save_testset(self, testset: Testset, path: Path) -> dict[Any, Any]:
        dataframe = testset.to_pandas()
        dataframe.to_csv(path_or_buf=path, index=False)

        return build_reference_map(testset=dataframe)

    def generate_reference_map(
        self,
        path: str,
        chunks_range: int | None,
        testset_size: int | None,
    ):
        chunks = self.vectorstore_service.get_index_chunks()

        if not chunks:
            raise ServiceError(
                503,
                "index not loaded",
                "INDEX_NOT_LOADED",
            )

        testset_path = (paths.data.test_data / path).with_suffix('.csv')

        if testset_path.exists():
            raise BadRequestError(
                detail=f"testset already exists: {path}",
                code="TESTSET_ALREADY_EXISTS",
            )

        generation_llm = self.model_registry_service.generation_llm

        if generation_llm is None:
            raise ServiceError(
                503,
                "generation LLM is unavailable",
                "GENERATION_LLM_NOT_READY",
            )

        generation_embeddings = (
            self.model_registry_service.generation_embeddings
        )

        if generation_embeddings is None:
            raise ServiceError(
                503,
                "generation embeddings are unavailable",
                "GENERATION_EMBEDDINGS_NOT_READY",
            )

        generator = self._build_ragas_generator(
            generator_llm=generation_llm,
            generator_embeddings=generation_embeddings,
        )

        testset = self._run_generator(
            generator=generator,
            chunks=(
                chunks
                if chunks_range is None
                else chunks[:chunks_range]
            ),
            testset_size=testset_size or settings.testset.size,
        )

        reference_map = self._save_testset(testset=testset, path=testset_path)
        self.reference_map = reference_map
