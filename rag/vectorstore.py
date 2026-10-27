from __future__ import annotations

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config.settings import settings
from rag import NomicOllamaEmbeddings

INDEX_FILE = settings.vectorstore_dir / "index.faiss"
PKL_FILE = settings.vectorstore_dir / "index.pkl"


def index_exists() -> bool:
    return INDEX_FILE.exists() and PKL_FILE.exists()

def build_index(
    chunks: list[Document],
    embeddings: NomicOllamaEmbeddings
) -> FAISS:
    index = FAISS.from_documents(chunks, embeddings)
    index.save_local(str(settings.vectorstore_dir))
    return index

def get_index_chunks(index: FAISS) -> list[Document]:
    ids = list(index.index_to_docstore_id.values());
    return list(index.get_by_ids(ids))