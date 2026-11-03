from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from src.core.settings import settings


def get_reranker() -> CrossEncoder:
    return CrossEncoder(
        model_name_or_path="cross-encoder/ms-marco-MiniLM-L-6-v2",
        token=settings.hf_token.get_secret_value(),
    )

def rerank_chunks(
    reranker: CrossEncoder,
    query: str, 
    chunks: list[Document], 
    top_k: int = 5,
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
    
    return [chunk for chunk, _ in ranked_chunks[:top_k]]
