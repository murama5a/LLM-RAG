import logging
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings

from src.core.settings import settings
from src.models.llm_client import is_model_available

logger = logging.getLogger(__name__)


class NomicOllamaEmbeddings(OllamaEmbeddings):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed_texts = [f"search_document: {text}" for text in texts]
        return super().embed_documents(prefixed_texts)

    def embed_query(self, text: str) -> list[float]:
        prefixed_text = f"search_query: {text}"
        return super().embed_query(prefixed_text)

def get_gen_embeddings() -> Optional[NomicOllamaEmbeddings]:
    model = settings.gen.embedding_model
    
    if is_model_available(model):
        return NomicOllamaEmbeddings(
            model=model,
            base_url=settings.ollama_base_url,
        )
    else:
        return None

def get_eval_embeddings() -> Optional[HuggingFaceEmbeddings]:
    try:
        return HuggingFaceEmbeddings(
            model_name=settings.eval.embedding_model,
            model_kwargs={
                "token": settings.hf_token.get_secret_value()
            }, 
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception as e:
        logger.error(
            "Failed to initialize evaluation embedding model: %s",
            e,
        )
        return None
