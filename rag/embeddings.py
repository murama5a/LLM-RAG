from __future__ import annotations
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings
from config.settings import settings

class NomicOllamaEmbeddings(OllamaEmbeddings):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed_texts = [f"search_document: {text}" for text in texts]
        return super().embed_documents(prefixed_texts)

    def embed_query(self, text: str) -> list[float]:
        prefixed_text = f"search_query: {text}"
        return super().embed_query(prefixed_text)

def get_gen_embeddings() -> NomicOllamaEmbeddings:
    return NomicOllamaEmbeddings(
        model="nomic-embed-text",
        base_url=settings.ollama_base_url
    )

def get_eval_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"token": settings.hf_token}, 
        encode_kwargs={"normalize_embeddings": True}
    )
