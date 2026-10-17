from __future__ import annotations
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaEmbeddings

class NomicOllamaEmbeddings(OllamaEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed_texts = [f"search_document: {text}" for text in texts]
        return super().embed_documents(prefixed_texts)

    def embed_query(self, text: str) -> list[float]:
        prefixed_text = f"search_query: {text}"
        return super().embed_query(prefixed_text)

def get_gen_embeddings() -> NomicOllamaEmbeddings:
    return NomicOllamaEmbeddings(model="nomic-embed-text")

def get_eval_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        encode_kwargs={"normalize_embeddings": True}
    )
