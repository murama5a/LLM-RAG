from langchain_community.vectorstores import FAISS
from sentence_transformers import CrossEncoder
from config.settings import settings

_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(
            model_name_or_path="cross-encoder/ms-marco-MiniLM-L-6-v2",
            token=settings.hf_token
        )
    return _reranker

def retrieve_top_k_results(index: FAISS, query: str, k: int = 50) -> list:
    retriever = index.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)

def rerank_documents(query: str, docs: list, top_k: int = 5) -> list:
    reranker = get_reranker()
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)
    ranked_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked_docs[:top_k]]