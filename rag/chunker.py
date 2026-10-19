from __future__ import annotations
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from collections import defaultdict

def split_documents(
        documents: list[Document], 
        chunk_size: int=1000, 
        chunk_overlap: int=200
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    counters: dict[str, int] = defaultdict(int)
    for doc in chunks:
        source = doc.metadata.get("source", "unknown")
        # chunk_index — порядковый номер чанка внутри конкретного файла,
        # а не во всём списке chunks
        doc.metadata["chunk_index"] = counters[source]
        counters[source] += 1
    return chunks