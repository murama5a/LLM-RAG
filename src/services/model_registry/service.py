import logging
import os
from typing import Any

import ollama
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_ollama import ChatOllama
from openai import AsyncOpenAI
from ragas.embeddings import BaseRagasEmbedding, embedding_factory
from ragas.embeddings.huggingface_provider import HuggingFaceEmbeddings
from ragas.llms import InstructorBaseRagasLLM, llm_factory
from sentence_transformers import CrossEncoder

from src.core.paths import paths
from src.core.settings import settings
from src.services.model_registry.embeddings import NomicOllamaEmbeddings
from src.services.model_registry.schemas import (
    HuggingfaceInfo,
    ModelRegistryInfo,
    OllamaInfo,
    RerankerInfo,
)

logger = logging.getLogger(__name__)


class ModelRegistryService:
    def __init__(self):
        self._available_models = self._get_available_ollama_models()
        self._generation_llm = self._get_generation_llm()
        self._evaluation_llm = self._get_evaluation_llm()
        self._generation_embeddings = self._get_generation_embeddings()
        self._evaluation_embeddings = self._get_evaluation_embeddings()
        self._reranker = self._get_reranker()

    @property
    def generation_llm(self) -> ChatOllama | None:
        return self._generation_llm

    @property
    def evaluation_llm(self) -> InstructorBaseRagasLLM | None:
        return self._evaluation_llm

    @property
    def generation_embeddings(self) -> CacheBackedEmbeddings | None:
        return self._generation_embeddings

    @property
    def evaluation_embeddings(self) -> BaseRagasEmbedding | None:
        return self._evaluation_embeddings

    @property
    def reranker(self) -> CrossEncoder | None:
        return self._reranker

    def _get_available_ollama_models(self):
        try:
            return ollama.list()['models']
        except ConnectionError:
            return None

    def _is_ollama_model_available(self, model_name: str) -> bool:
        if self._available_models is None:
            logger.info("Model '%s' not available locally", model_name)
            return False
        else:
            try:
                downloaded_names = [
                    m['model'] for m in self._available_models
                ]

                model = model_name.split('/')[-1].lower()

                if (model in downloaded_names
                        or f"{model}:latest" in downloaded_names
                    ):
                    logger.info("Model '%s' is available locally", model)
                    return True
                else:
                    logger.info("Model '%s' not found", model)
                    return False

            except Exception as e:
                logger.error("%s: %s", model_name, e)
            return False

    def _get_generation_llm(self) -> ChatOllama | None:
        model = settings.llm.generation.model

        if self._is_ollama_model_available(model):
            return ChatOllama(
                model=model,
                temperature=settings.llm.generation.temperature,
                top_p=settings.llm.generation.top_p,
                top_k=settings.llm.generation.top_k,
                keep_alive=settings.llm.generation.keep_alive,
                base_url=settings.ollama_base_url,
                reasoning=False,
            )
        else:
            return None

    def _get_evaluation_llm(self) -> InstructorBaseRagasLLM | None:
        model = settings.llm.evaluation.model

        if self._is_ollama_model_available(model):
            client = AsyncOpenAI(
                api_key="ollama",
                base_url=f"{settings.ollama_base_url.rstrip('/')}/v1",
                timeout=600.0,
                max_retries=2,
            )

            return llm_factory(
                model=settings.llm.evaluation.model,
                provider="openai",
                client=client,
                max_tokens=8192,
            )
        else:
            return None

    def _get_generation_embeddings(
        self,
        batch_size: int | None = None,
    ) -> CacheBackedEmbeddings | None:
        model = settings.embeddings.generation.model
        default_batch_size = settings.embeddings.generation.batch_size

        if self._is_ollama_model_available(model):
            non_cached_embeddings = NomicOllamaEmbeddings(
                batch_size=batch_size or default_batch_size,
                model=model,
                base_url=settings.ollama_base_url,
            )

            return CacheBackedEmbeddings.from_bytes_store(
                underlying_embeddings=non_cached_embeddings,
                document_embedding_cache=(
                    LocalFileStore(paths.cache.generation_embeddings / model)
                ),
                batch_size=batch_size or default_batch_size,
                key_encoder="blake2b",
            )
        else:
            return None

    def _get_evaluation_embeddings(self) -> HuggingFaceEmbeddings | None:
        try:
            os.environ["HF_TOKEN"] = settings.hf_token.get_secret_value()

            return embedding_factory(
                "huggingface",
                model=settings.embeddings.evaluation.model,
                cache_folder=str(paths.cache.evaluation_embeddings),
                normalize_embeddings=True,
            )
        except Exception as error:
            logger.error(
                "Failed to initialize evaluation embedding model: %s", error)
            return None

    def _get_reranker(self) -> CrossEncoder | None:
        try:
            cache_dir = str(paths.cache.reranker)

            return CrossEncoder(
                model_name_or_path=settings.reranking.model,
                token=settings.hf_token.get_secret_value(),
                model_kwargs={"cache_dir": cache_dir},
                processor_kwargs={"cache_dir": cache_dir},
            )
        except Exception as e:
            logger.error("Failed to initialize cross-encoder: %s", e)
            return None

    def _get_ollama_model_info(
        self,
        model_name: str,
    ) -> dict[str, Any] | None:
        try:
            response = ollama.show(model=model_name)
        except ConnectionError:
            return None

        if response.details is None:
            logger.warning(
                "Model '%s' has no details in ollama.show()",
                model_name,
            )
            return None
        else:
            return response.details.model_dump()

    def create_generation_embeddings(
        self,
        batch_size: int | None,
    ) -> CacheBackedEmbeddings | None:
        """
        Создает новый экземпляр эмбеддингов с указанным ``batch_size``
        """
        return self._get_generation_embeddings(batch_size=batch_size)

    def ollama_info(self, model_name: str) -> OllamaInfo | None:
        model_info = self._get_ollama_model_info(model_name=model_name)

        if model_info is None:
            return None

        return OllamaInfo(
            model=model_name,
            family=str(model_info.get("family")),
            parameter_size=str(model_info.get("parameter_size")),
            quantization_level=str(model_info.get("quantization_level")),
        )

    def huggingface_info(
        self,
        model_name: str,
    ) -> HuggingfaceInfo | None:
        if self.evaluation_embeddings is None:
            return None

        if not isinstance(self.evaluation_embeddings, HuggingFaceEmbeddings):
            return None

        model_info = self.evaluation_embeddings.model_instance

        try:
            return HuggingfaceInfo(
                model=model_name,
                family=model_info.__class__.__name__,
                embedding_dimension=model_info.get_embedding_dimension(),
                max_seq_length=model_info.max_seq_length,
                device=str(model_info.device),
            )
        except AttributeError as error:
            logger.warning("Failed to extract HF model info: %s", error)
            return None

    def reranker_info(self) -> RerankerInfo | None:
        if self.reranker is None:
            return None
        else:
            return RerankerInfo(
                model=settings.reranking.model,
                details={
                    "max_length": self.reranker.max_seq_length,
                    "device": str(self.reranker.device),
                },
            )

    def info(self) -> ModelRegistryInfo:
        """
        Возвращает метаданные всех моделей для ``/health``

        ``None`` в значении поля сигнализирует о том, что модель 
        недоступна (не загружена или не инициализирована) 
        """
        return ModelRegistryInfo(
            generation_llm=self.ollama_info(
                settings.llm.generation.model
            ),
            evaluation_llm=self.ollama_info(
                settings.llm.evaluation.model
            ),
            generation_embeddings=self.ollama_info(
                settings.embeddings.generation.model
            ),
            evaluation_embeddings=self.huggingface_info(
                settings.embeddings.evaluation.model
            ),
            reranker=self.reranker_info(),
        )
