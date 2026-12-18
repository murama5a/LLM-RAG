from collections import defaultdict
from pathlib import Path
from typing import Any

import structlog
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.paths import paths
from src.services.ingestion.schemas import (
    IngestionData,
    IngestionInfo,
    ParseResult,
    ScannedSources,
)

logger = structlog.get_logger(__name__)


class IngestionService:
    _loaders: dict[str, Any] = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".md": UnstructuredMarkdownLoader,
    }

    @property
    def supported_formats(self) -> frozenset[str]:
        return frozenset(self._loaders.keys())

    def _scan_sources(self) -> ScannedSources:
        sources_path = paths.data.sources
        supported: list[tuple[type, Path]] = []
        skipped: list[Path] = []

        for file_path in sources_path.rglob("*"):
            if not file_path.is_file():
                continue

            loader_class = self._loaders.get(file_path.suffix.lower())

            if loader_class is None:
                logger.info("source.skipped", file=file_path.name)

                skipped.append(file_path)
            else:
                supported.append((loader_class, file_path))

        return ScannedSources(supported=supported, skipped=skipped)

    def _parse_sources(self, sources: list[tuple]) -> ParseResult:
        loaded_sources: dict[str, int] = {}
        failed_sources: dict[str, str] = {}
        pages: list[Document] = []

        for loader_class, file_path in sources:
            try:
                loader = loader_class(str(file_path))
                loaded = loader.load()
                pages.extend(loaded)

                loaded_sources[file_path.name] = len(loaded)

                logger.info(
                    "source.parsed",
                    file=file_path.name,
                    pages=len(loaded),
                    outcome="success",
                )
            except Exception as error:
                failed_sources[file_path.name] = str(error)

                logger.warning(
                    "source.parsed",
                    file=file_path.name,
                    outcome="failure",
                    reason=type(error).__name__,
                    exc_info=True,
                )

        return ParseResult(
            pages=pages,
            loaded=loaded_sources,
            failed=failed_sources,
        )

    def _chunk_recursively(
        self,
        pages: list[Document],
        chunk_size: int,
        chunk_overlap: int,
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
            "sources.splitted",
            outcome="success",
            total_chunks=len(chunks),
        )

        return chunks

    def load_and_chunk_sources(
        self,
        chunk_size: int,
        chunk_overlap: int,
    ) -> IngestionData:
        sources = self._scan_sources()
        parse_result = self._parse_sources(sources=sources.supported)

        chunks = self._chunk_recursively(
            pages=parse_result.pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        return IngestionData(
            chunks=chunks,
            sources_info=parse_result.loaded or None,
            failed_sources_info=parse_result.failed or None,
            total_pages=len(parse_result.pages),
        )

    def info(self) -> IngestionInfo:
        scanned = self._scan_sources()

        return IngestionInfo(
            supported_formats=self.supported_formats,
            available_sources=(
                [p.name for _, p in scanned.supported]
                if scanned.supported
                else None
            ),
            skipped_sources=(
                [p.name for p in scanned.skipped]
                if scanned.skipped
                else None
            ),
            total_available=len(scanned.supported),
        )
