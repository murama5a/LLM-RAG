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


def load_documents(docs_dir: Path) -> list[Document]:
    documents = []
    
    for file_path in docs_dir.rglob("*"):
        if not file_path.is_file():
            continue
        
        loader_class = LOADERS.get(file_path.suffix.lower())
        
        if loader_class is None:
            logger.info(
                "Пропускаю %s: неподдерживаемый формат", 
                file_path.name
            )
            continue
        
        try:
            loader = loader_class(str(file_path))
            loaded = loader.load()
            documents.extend(loaded)
            
            logger.info(
                "Загружен %s: %d документов", 
                file_path.name, 
                len(loaded)
            )
        except Exception as e:
            logger.info(
                "Ошибка при загрузке %s: %s", 
                file_path.name, 
                e
            )
    
    return documents