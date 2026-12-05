from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document


@dataclass
class ScannedSources:
    supported: list[tuple[type, Path]]
    skipped: list[Path]


@dataclass
class ParseResult:
    pages: list[Document]
    loaded: dict[str, int]
    failed: dict[str, str]


@dataclass
class IngestionData:
    chunks: list[Document]
    total_pages: int
    sources_info: dict[str, int] | None
    failed_sources_info: dict[str, str] | None


@dataclass
class IngestionInfo:
    supported_formats: frozenset[str]
    total_available: int
    available_sources: list[str] | None
    skipped_sources: list[str] | None
