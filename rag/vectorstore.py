from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from rag import NomicOllamaEmbeddings, split_documents

DB_FAISS_PATH = Path(__file__).resolve().parent.parent / "faiss_local"
INDEX_FILE = DB_FAISS_PATH / "index.faiss"
PKL_FILE = DB_FAISS_PATH / "index.pkl"


def index_exists() -> bool:
    return INDEX_FILE.exists() and PKL_FILE.exists()

def prepare_index(
    documents: list[Document],
    embeddings: NomicOllamaEmbeddings,
    force_rebuild: bool = False
) -> tuple[list[Document], FAISS]:
    if not force_rebuild and index_exists():
        index = FAISS.load_local(str(DB_FAISS_PATH), embeddings, allow_dangerous_deserialization=True)
    else:
        chunks = split_documents(documents)
        index = FAISS.from_documents(chunks, embeddings)
        index.save_local(str(DB_FAISS_PATH))

    ids = list(index.index_to_docstore_id.values());
    chunks = list(index.get_by_ids(ids))

    return chunks, index
