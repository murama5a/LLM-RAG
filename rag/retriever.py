from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langfuse import observe, get_client


@observe(
    as_type="retriever",
    capture_input=False, 
    capture_output=False
)
def retrieve_top_k_results(
        index: FAISS, 
        query: str,
        k: int = 50
) -> list[Document]:
    observer = get_client()
    observer.update_current_span(input=query)

    if(index is None):
        raise RuntimeError(
            "An error occurred while initializing retriever: " \
            "index not found"
        )

    retriever = index.as_retriever(search_kwargs={"k": k})
    top_k_results = retriever.invoke(query)
    
    output_data = [
        {
            "document": Path(doc.metadata.get("source", "unknown")).name,
            "page_number": int(doc.metadata.get("page_label", 0)),
            "chunk_index": doc.metadata.get("chunk_index"),
            "chunk": f"{doc.page_content[:200]}..."     
        }
        for doc in top_k_results
    ]

    observer.update_current_span(output=output_data)

    return top_k_results