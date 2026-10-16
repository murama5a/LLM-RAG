from langchain_community.vectorstores import FAISS
from rag import split_documents, build_index, retrieve_top_k_results, rerank_documents

def prepare_index(documents, embeddings):
    chunks = split_documents(documents)
    return chunks, build_index(chunks, embeddings)


def retrieve_contexts(index, question, top_k_retrieve=50, top_k_final=5):
    top_k_results = retrieve_top_k_results(index, question, top_k_retrieve)
    sorted_results = rerank_documents(question, top_k_results, top_k_final)
    contexts = [doc.page_content for doc in sorted_results]
    return sorted_results, contexts