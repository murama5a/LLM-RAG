from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from src.core.paths import paths

def index_exists() -> bool:
    return (
        paths.service.index_file.exists() 
        and paths.service.pkl_file.exists()
    )

def build_index(
    chunks: list[Document],
    embeddings: OllamaEmbeddings,
) -> FAISS:
    index = FAISS.from_documents(
        documents=chunks, 
        embedding=embeddings
    )
    index.save_local(folder_path=str(paths.service.vectorstore))

    return index

def get_index_chunks(index: FAISS) -> list[Document]:
    ids = list(index.index_to_docstore_id.values());
    return list(index.get_by_ids(ids))
