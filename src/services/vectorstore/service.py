from importlib.metadata import version

import structlog
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.core.exceptions import ServiceError
from src.core.paths import paths
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.services.vectorstore.schemas import VectorstoreData, VectorstoreInfo

logger = structlog.get_logger(__name__)


class VectorstoreService:
    def __init__(
        self,
        ingestion_service: IngestionService,
        model_registry_service: ModelRegistryService,
    ):
        self._index: FAISS | None = None
        self.ingestion_service: IngestionService = ingestion_service
        self.model_registry_service: ModelRegistryService = (
            model_registry_service
        )

    @property
    def index(self) -> FAISS:
        if self._index is None:
            raise ServiceError(
                status_code=503,
                detail="Index is not loaded",
                code="INDEX_NOT_LOADED",
            )
        return self._index

    def _get_version(self) -> str:
        try:
            return version("faiss-cpu")
        except Exception as error:
            logger.warning(
                "index.version_extracted",
                outcome="failure",
                reason=type(error).__name__,
                exc_info=True,
            )

            return "unknown"

    def _index_exists(self) -> bool:
        return (
            paths.service.index_file.exists()
            and paths.service.pkl_file.exists()
        )

    def _construct_index(
        self,
        chunks: list[Document],
        generation_embeddings: CacheBackedEmbeddings,
    ) -> FAISS:
        try:
            index = FAISS.from_documents(
                documents=chunks,
                embedding=generation_embeddings,
            )
        except ConnectionError:
            raise
        except Exception as error:
            logger.warning(
                "index.constructed",
                outcome="failure",
                reason=type(error).__name__,
                exc_info=True,
            )

            raise ServiceError(
                status_code=503,
                detail="unable to build the index, "
                "try to change chunking settings or load another docs",
                code="INDEX_NOT_BUILT",
            )

        index.save_local(folder_path=str(paths.service.vectorstore))

        return index

    def get_index_chunks(self) -> list[Document]:
        if self._index is not None:
            ids = list(self._index.index_to_docstore_id.values())
            docs = self._index.get_by_ids(ids)
            return [doc for doc in docs if doc is not None]
        return []

    def load_index(self) -> None:
        """
            Загружает векторное хранилище (если существует)

            Raises:
                ServiceError: если недоступны эмбеддинги (
                ``GENERATION_EMBEDDINGS_NOT_READY``), векторное 
                хранилище не существует (``INDEX_NOT_EXISTS``), а также 
                если не удалось загрузить векторное хранилище (
                ``INDEX_NOT_LOADED``)

            Note:
                Обновляет ``self.index``
        """
        generation_embeddings = (
            self.model_registry_service.generation_embeddings
        )

        if generation_embeddings is None:
            raise ServiceError(
                503,
                "generation embeddings are unavailable",
                "GENERATION_EMBEDDINGS_NOT_READY",
            )
        if not self._index_exists():
            raise ServiceError(
                status_code=503,
                detail="index not exists, rebuild is required",
                code="INDEX_NOT_EXISTS",
            )

        try:
            index = FAISS.load_local(
                folder_path=str(paths.service.vectorstore),
                embeddings=generation_embeddings,
                allow_dangerous_deserialization=True,
            )

            logger.info("index.loaded", outcome="success")
        except Exception as error:
            logger.warning(
                "index.loaded",
                outcome="failure",
                reason=type(error).__name__,
                exc_info=True,
            )

            raise ServiceError(
                status_code=503,
                detail="unable to load index, rebuild is required",
                code="INDEX_NOT_LOADED",
            )

        self._index = index

    def build_index(
        self,
        chunk_size: int,
        chunk_overlap: int,
        batch_size: int | None = None,
    ) -> VectorstoreData:
        """
            Строит векторное хранилище на основе указанных параметров

            Args:
                chunk_size: размер чанков, используемых для генерации 
                векторного хранилища
                chunk_overlap: размер области пересечения данных в чанках 
                batch_size: количество фрагментов данных, которые модель 
                эмбеддингов обрабатывает за один запрос

            Raises:
                ServiceError: если недоступны эмбеддинги (
                ``GENERATION_EMBEDDINGS_NOT_READY``) или недоступен провайдер 
                LLM/эмбеддингов (``OLLAMA_UNAVAILABLE``), а также если не 
                удалось построить векторное хранилище (``INDEX_NOT_BUILT``)

            Returns:
                ``VectorstoreData`` с экземпляром построенного векторного 
                хранилища, а также с чанками, и информацией о документах, 
                которые использовались для построения векторного хранилища 
                и/или при обработке которых возникли ошибки

            Note:
                Обновляет ``self.index``
        """

        logger.info(
            "index.build_started",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            batch_size=batch_size,
        )

        generation_embeddings = (
            self.model_registry_service.generation_embeddings
            if batch_size is None
            else self.model_registry_service.create_generation_embeddings(
                batch_size=batch_size,
            )
        )

        if generation_embeddings is None:
            raise ServiceError(
                503,
                "generation embeddings are unavailable",
                "GENERATION_EMBEDDINGS_NOT_READY",
            )

        try:
            ingestion_data = self.ingestion_service.load_and_chunk_sources(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            index = self._construct_index(
                chunks=ingestion_data.chunks,
                generation_embeddings=generation_embeddings,
            )
        except ServiceError:
            raise
        except ConnectionError:
            raise ServiceError(
                status_code=503,
                detail="embeddings provider is unavailable",
                code="OLLAMA_UNAVAILABLE",
            )

        self._index = index

        logger.info(
            "index.build_completed",
            total_chunks=len(ingestion_data.chunks),
            total_pages=ingestion_data.total_pages,
            total_sources=(
                len(ingestion_data.sources_info)
                if ingestion_data.sources_info is not None
                else 0
            ),
            failed_sources=(
                len(ingestion_data.failed_sources_info)
                if ingestion_data.failed_sources_info is not None
                else 0
            ),
        )

        return VectorstoreData(
            index=index,
            ingestion_data=ingestion_data,
        )

    def info(self) -> VectorstoreInfo:
        return VectorstoreInfo(
            type="FAISS",
            version=self._get_version(),
            index_exists=self._index_exists(),
            index_is_loaded=self._index is not None,
            total_chunks=len(self.get_index_chunks()),
        )
