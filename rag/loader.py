from __future__ import annotations

import logging
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader, 
    TextLoader, 
    UnstructuredMarkdownLoader
)
from langchain_core.documents import Document

LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader
}

logger = logging.getLogger(__name__)


def get_sources(docs_dir: Path) -> list[tuple]:
    sources = []
    
    for file_path in docs_dir.rglob("*"):
        if not file_path.is_file():
            continue
            
        loader_class = LOADERS.get(file_path.suffix.lower())
            
        if loader_class is None:
            logger.info(
                "Skipping '%s': unsupported format", 
                file_path.name
            )
            continue
        else:
            sources.append((loader_class, file_path))

    return sources

def load_documents(sources: list[tuple]) -> list[Document]:
    documents = []

    for loader_class, file_path in sources:
        try:
            loader = loader_class(str(file_path))
            loaded = loader.load()
            documents.extend(loaded)
                    
            logger.info(
                "Loaded successfully - %s: %d pages", 
                file_path.name, 
                len(loaded)
            )
        except Exception as e:
            logger.info(
                "An error occured while loading '%s': %s", 
                file_path.name, 
                e
            )
    
    return documents