from __future__ import annotations
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from pydantic import SecretStr
from sentence_transformers import CrossEncoder
from config.settings import settings

def get_reranker() -> CrossEncoder:
    if isinstance(settings.hf_token, SecretStr):
        token = settings.hf_token.get_secret_value()
    return CrossEncoder(
        model_name_or_path="cross-encoder/ms-marco-MiniLM-L-6-v2",
        token=token
    )

def retrieve_top_k_results(
        index: FAISS, 
        query: str, 
        k: int = 50
) -> list[Document]:
    retriever = index.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)

def rerank_documents(
        reranker: CrossEncoder,
        query: str, 
        docs: list[Document], 
        top_k: int = 5
) -> list[Document]:
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    max_score = max(scores)
    for i, doc in enumerate(docs):
        doc.metadata["reranker_score"] = round(float(scores[i]),4)
        doc.metadata["relative_score"] = round(float(scores[i]/max_score),4)
    ranked_docs = sorted(
        zip(docs, scores), 
        key=lambda x: x[1], 
        reverse=True
    )
    return [doc for doc, _ in ranked_docs[:top_k]]