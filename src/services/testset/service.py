from pathlib import Path
from typing import Any, cast

import structlog
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_core.documents import Document
from openai import AsyncOpenAI
from ragas.cache import DiskCacheBackend
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.testset import Testset, TestsetGenerator

from src.core.exceptions import BadRequestError, ServiceError
from src.core.paths import paths
from src.core.settings import settings
from src.services.model_registry.service import ModelRegistryService
from src.services.testset.utils import build_reference_map, load_reference_map
from src.services.vectorstore.service import VectorstoreService

logger = structlog.get_logger(__name__)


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
                file_name=settings.active_testset,
            )

            self.reference_map = reference_map
        except Exception as error:
            logger.warning(
                "reference_map.initialized",
                outcome="failure",
                reason=type(error).__name__,
                exc_info=True,
            )

    def _build_ragas_generator(
        self,
        generator_embeddings: CacheBackedEmbeddings,
    ) -> TestsetGenerator:
        client = AsyncOpenAI(
            api_key="ollama",
            base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
            timeout=120.0,
        )

        cache = DiskCacheBackend(cache_dir=str(paths.cache.ragas))

        ragas_llm = llm_factory(
            model=settings.llm.generation.model,
            provider="openai",
            client=client,
            reasoning_effort="none",
            cache=cache,
        )

        wrapped_embedding_model = LangchainEmbeddingsWrapper(
            generator_embeddings,
            cache=cache,
        )

        return TestsetGenerator(
            llm=ragas_llm,  # type: ignore[arg-type]
            embedding_model=wrapped_embedding_model,
        )

    def _run_generator(
        self,
        generator: TestsetGenerator,
        chunks: list[Document],
        testset_size: int,
    ) -> Testset:
        try:
            logger.info(
                "generator.run_started",
                chunks_range=len(chunks),
                testset_size=testset_size,
            )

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
            logger.warning(
                "testset.generated",
                outcome="failure",
                reason=type(error).__name__,
                exc_info=True,
            )

            raise BadRequestError(
                detail="Testset not created, try with another parameters",
                code="TESTSET_NOT_CREATED",
            )

        logger.info("generator.run_completed")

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
    ) -> None:
        """
            Генерирует тестовый набор, состоящий из пар "вопрос, референс", 
            сохраняет сгенерированный тестовый набор в файл в формате ``.csv``

            Args:
                path: название тестового набора 
                chunks_range: количество чанков из векторного хранилища, 
                используемых для генерации тестового набора (при значении, 
                равном ``None`` используются все доступные чанки)
                testset_size: размер тестового набора (количества пар 
                "вопрос, референс"; при значении, равном ``None`` будет 
                задано значение, указанное в ``settings.testset.size``)

            Raises:
                ServiceError: если индекс не загружен (``INDEX_NOT_LOADED``), 
                недоступны эмбеддинги (``GENERATION_EMBEDDINGS_NOT_READY``) 
                или недоступен провайдер LLM/эмбеддингов (
                ``OLLAMA_UNAVAILABLE``)
                BadRequestError: если тестовый набор с указанным именем 
                существует (``TESTSET_ALREADY_EXISTS``) или не удалось 
                сгенерировать тестовый набор на основе переданных в 
                запросе параметров (``TESTSET_NOT_CREATED``)

            Note:
                Обновляет ``self.reference_map``, сохраняет тестовый набор в 
                директории ``paths.data.test_data`` с указанным именем,
                расширение ``.csv`` добавляется автоматически
        """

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
            generator_embeddings=generation_embeddings,
        )

        logger.info(
            "testset_generation_started",
            path=path,
            chunks_range=chunks_range,
            testset_size=testset_size,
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

        logger.info(
            "testset.generated",
            outcome="success",
            file_name=testset_path.name,
        )
