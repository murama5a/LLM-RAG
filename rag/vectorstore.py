from __future__ import annotations
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rag.embeddings import NomicOllamaEmbeddings

DB_FAISS_PATH = Path("faiss_local")
INDEX_FILE = DB_FAISS_PATH / "index.faiss"
PKL_FILE = DB_FAISS_PATH / "index.pkl"

def index_exists() -> bool:
    return INDEX_FILE.exists() and PKL_FILE.exists()

def build_index(
        documents: list[Document], 
        embeddings: NomicOllamaEmbeddings,
        force_rebuild: bool = False
) -> FAISS:
    if not force_rebuild and index_exists():
        return FAISS.load_local(
            str(DB_FAISS_PATH), 
            embeddings, 
            allow_dangerous_deserialization=True
        )
    
    index = FAISS.from_documents(documents, embeddings)
    index.save_local(str(DB_FAISS_PATH))
    return index