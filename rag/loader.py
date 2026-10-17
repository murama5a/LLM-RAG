from __future__ import annotations
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader, 
    TextLoader, 
    UnstructuredMarkdownLoader
)

LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader
}

def load_documents(docs_dir: Path) -> list[Document]:
    documents = []
    
    for file_path in docs_dir.rglob("*"):
        if not file_path.is_file():
            continue
        
        loader_class = LOADERS.get(file_path.suffix.lower())
        
        if loader_class is None:
            print(f"Пропускаю {file_path.name}: неподдерживаемый формат")
            continue
        
        try:
            loader = loader_class(str(file_path))
            loaded = loader.load()
            documents.extend(loaded)
            print(
                f"Загружен {file_path.name}: {len(loaded)} документов"
            )
        except Exception as e:
            print(f"Ошибка при загрузке {file_path.name}: {e}")
    
    return documents