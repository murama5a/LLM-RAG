from pathlib import Path

from langchain_core.documents import Document

from src.api.v1.dto.query import Source


def build_sources(docs: list[Document]) -> list[Source]:
    return [
        Source(
            document=Path(doc.metadata.get("source", "unknown")).name,
            page_number=str(doc.metadata.get("page_label", 0)),
            chunk_index=doc.metadata.get("chunk_index"),
            reranker_score=doc.metadata.get("reranker_score"),
            relative_score=doc.metadata.get("relative_score"),
            chunk=f"{doc.page_content[:500]}...",
        )
        for doc in docs
    ]
