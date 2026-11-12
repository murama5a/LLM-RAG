import logging

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


def rerank_chunks(
    reranker: CrossEncoder,
    query: str, 
    chunks: list[Document], 
    top_k_final: int,
) -> list[Document]:
    pairs = [(query, chunk.page_content) for chunk in chunks]
    
    scores = reranker.predict(pairs)
    max_score = max(abs(scores))
    
    for i, chunk in enumerate(chunks):
        chunk.metadata["reranker_score"] = round(float(scores[i]), 4)
        chunk.metadata["relative_score"] = round(
            float(scores[i]/max_score), 4
        )
    
    ranked_chunks = sorted(
        zip(chunks, scores), 
        key=lambda x: x[1], 
        reverse=True,
    )
    
    return [chunk for chunk, _ in ranked_chunks[:top_k_final]]
