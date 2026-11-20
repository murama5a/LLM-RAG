import logging

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from pydantic import Field

from src.core.paths import paths
from src.core.settings import settings
from src.models.llm_client import is_model_available

logger = logging.getLogger(__name__)


class NomicOllamaEmbeddings(OllamaEmbeddings):
    batch_size: int = Field(gt=0)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed_texts = [f"search_document: {text}" for text in texts]

        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), self.batch_size):
            batch = prefixed_texts[i: i + self.batch_size]
            all_embeddings.extend(super().embed_documents(batch))

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        prefixed_text = f"search_query: {text}"
        return super().embed_query(prefixed_text)


def create_gen_embeddings(
    batch_size: int | None = settings.embeddings.generation.batch_size
) -> CacheBackedEmbeddings | None:
    model = settings.embeddings.generation.model

    if is_model_available(model):
        non_cached_embeddings = NomicOllamaEmbeddings(
            batch_size=batch_size,
            model=model,
            base_url=settings.ollama_base_url,
        )

        return CacheBackedEmbeddings.from_bytes_store(
            underlying_embeddings=non_cached_embeddings,
            document_embedding_cache=(
                LocalFileStore(paths.cache.generation_embeddings / model)
            ),
            batch_size=batch_size,
            key_encoder="blake2b",
        )
    else:
        return None


def create_eval_embeddings() -> HuggingFaceEmbeddings | None:
    try:
        return HuggingFaceEmbeddings(
            model_name=settings.embeddings.evaluation.model,
            cache_folder=str(paths.cache.evaluation_embeddings),
            model_kwargs={
                "token": settings.hf_token.get_secret_value(),
            },
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as e:
        logger.error(
            "Failed to initialize evaluation embedding model: %s",
            e,
        )
        return None
