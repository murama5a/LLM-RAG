from langchain_ollama import OllamaEmbeddings
from pydantic import Field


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
