from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass
class RetrievalData:
    docs: list[Document]
    retrieval_ms: int
    reranking_ms: int
    total_ms: int
