import logging
from collections import defaultdict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def chunk_recursively(
    pages: list[Document], 
    chunk_size: int=1000, 
    chunk_overlap: int=200,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = splitter.split_documents(pages)
    counters: dict[str, int] = defaultdict(int)

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        # chunk_index — порядковый номер чанка внутри конкретного файла,
        # а не во всём списке chunks
        chunk.metadata["chunk_index"] = counters[source]
        counters[source] += 1

    logger.info(
        "Sources split operation complete, total chunks: %d", 
        len(chunks),
    )

    return chunks
