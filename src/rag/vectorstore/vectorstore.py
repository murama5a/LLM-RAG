import logging

from langchain_community.vectorstores import FAISS
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_core.documents import Document

from src.core.paths import paths
from src.core.exceptions import ServiceError

logger = logging.getLogger(__name__)


def index_exists() -> bool:
    return (
        paths.service.index_file.exists()
        and paths.service.pkl_file.exists()
    )


def build_index(
    chunks: list[Document],
    embeddings: CacheBackedEmbeddings,
) -> FAISS:
    try:
        index = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )
    except Exception as error:
        logger.warning("Failed to build index: %s", error)

        raise ServiceError(
            status_code=503,
            detail="error: unable to build the index, "
            "try to change chunking settings or load another docs",
            code="INDEX_NOT_BUILT"
        )

    index.save_local(folder_path=str(paths.service.vectorstore))

    return index


def get_index_chunks(index: FAISS) -> list[Document]:
    ids = list(index.index_to_docstore_id.values())
    return list(index.get_by_ids(ids))
