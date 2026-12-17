import pytest
from pathlib import Path
from unittest.mock import Mock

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
from src.services.ingestion.service import IngestionService


@pytest.mark.parametrize(
    "files, supported, skipped",
    [
        (["file1.txt", "file2.doc"], 1, 1),
        (["file1.PDF", "file2.md"], 2, 0),
        (["file1.docx", "file2.CSV"], 0, 2),
    ],
    ids=[
        "supported_and_skipped",
        "only_supported_no_skipped",
        "only_skipped_no_supported",
    ]
)
def test_scan_sources_returns_scanned_sources(
    files,
    supported,
    skipped,
    tmp_path,
    mocker,
):
    for file in files:
        (tmp_path / file).write_text("content")

    dir = "subdir"

    (tmp_path / dir).mkdir()

    mocker.patch.object(paths.data, "sources", tmp_path)

    service = IngestionService()

    scanned_sources = service._scan_sources()

    assert isinstance(scanned_sources, ScannedSources)

    assert len(scanned_sources.supported) == supported
    assert len(scanned_sources.skipped) == skipped
    assert dir not in scanned_sources.skipped


def test_parse_sources_returns_parse_result():
    first_doc_pages = [Document(page_content="content_a")]
    second_doc_pages = [
        Document(page_content="content_b"),
        Document(page_content="content_c"),
    ]

    first_loader_class = Mock(spec=PyPDFLoader)
    first_loader_class.return_value.load.return_value = first_doc_pages

    second_loader_class = Mock(spec=UnstructuredMarkdownLoader)
    second_loader_class.return_value.load.return_value = second_doc_pages

    error_message = "parsing error"

    third_loader_class = Mock(spec=TextLoader)
    third_loader_class.side_effect = Exception(error_message)

    first_file = "file1.pdf"
    second_file = "file2.md"
    third_file = "file3.txt"

    sources = [
        (first_loader_class, Path(f"/fake/{first_file}")),
        (second_loader_class, Path(f"/fake/{second_file}")),
        (third_loader_class, Path(f"/fake/{third_file}")),
    ]

    service = IngestionService()

    parsed_sources = service._parse_sources(sources=sources)

    assert isinstance(parsed_sources, ParseResult)

    assert len(parsed_sources.pages) == (
        len(first_doc_pages) + len(second_doc_pages)
    )

    assert len(parsed_sources.loaded) == 2
    assert parsed_sources.loaded[first_file] == len(first_doc_pages)
    assert parsed_sources.loaded[second_file] == len(second_doc_pages)

    assert len(parsed_sources.failed) == 1
    assert parsed_sources.failed[third_file] == error_message


def test_chunk_recursively_returns_chunks(mocker):
    first_source = "first_test_source"
    second_source = "second_test_source"

    chunks = [
        Document(
            page_content="content_a",
            metadata={"source": first_source},
        ),
        Document(
            page_content="content_b",
            metadata={"source": first_source},
        ),
        Document(
            page_content="content_c",
            metadata={"source": second_source},
        ),
    ]

    mocker.patch.object(
        RecursiveCharacterTextSplitter,
        "split_documents",
        return_value=chunks
    )

    service = IngestionService()

    parsed_sources = service._chunk_recursively(
        pages=[
            Document(page_content="content_d"),
            Document(page_content="content_e"),
        ],
        chunk_size=1000,
        chunk_overlap=200,
    )

    assert len(parsed_sources) == 3

    assert parsed_sources[0].metadata["chunk_index"] == 0
    assert parsed_sources[0].metadata["source"] == first_source

    assert parsed_sources[1].metadata["chunk_index"] == 1
    assert parsed_sources[1].metadata["source"] == first_source

    assert parsed_sources[2].metadata["chunk_index"] == 0
    assert parsed_sources[2].metadata["source"] == second_source


def test_load_and_chunk_sources_returns_ingestion_data(mocker):
    file_path = "file1.pdf"

    loaded_sources = {file_path: 2}

    service = IngestionService()

    mocker.patch.object(
        IngestionService,
        "_scan_sources",
        return_value=ScannedSources(
            supported=[(Mock(spec=PyPDFLoader), Path(f"/fake/{file_path}"))],
            skipped=[],
        )
    )

    pages = [
        Document(page_content="content_a"),
        Document(page_content="content_b"),
    ]

    mocker.patch.object(
        IngestionService,
        "_parse_sources",
        return_value=ParseResult(
            pages=pages,
            loaded=loaded_sources,
            failed={},
        )
    )

    chunks = [
        Document(
            page_content="content_c",
            metadata={"source": file_path, "chunk_index": 0},
        ),
        Document(
            page_content="content_d",
            metadata={"source": file_path, "chunk_index": 1},
        ),
    ]

    mocker.patch.object(
        IngestionService,
        "_chunk_recursively",
        return_value=chunks
    )

    ingestion_data = service.load_and_chunk_sources(
        chunk_size=1000,
        chunk_overlap=200
    )

    assert isinstance(ingestion_data, IngestionData)

    assert ingestion_data.chunks == chunks
    assert ingestion_data.sources_info == loaded_sources
    assert ingestion_data.failed_sources_info is None
    assert ingestion_data.total_pages == len(pages)


def test_info_returns_ingestion_info(mocker):
    first_file_path = "file1.pdf"
    second_file_path = "file2.doc"
    third_file_path = "file3.TXT"

    supported_sources = [
        (Mock(spec=PyPDFLoader), Path(f"/fake/{first_file_path}")),
        (Mock(spec=TextLoader), Path(f"/fake/{third_file_path}")),
    ]

    skipped_sources = [Path(f"/fake/{second_file_path}")]

    service = IngestionService()

    mocker.patch.object(
        IngestionService,
        "_scan_sources",
        return_value=ScannedSources(
            supported=supported_sources,
            skipped=skipped_sources,
        )
    )

    service_info = service.info()

    assert isinstance(service_info, IngestionInfo)

    assert service_info.supported_formats == service.supported_formats
    assert service_info.total_available == len(supported_sources)
    assert second_file_path in service_info.skipped_sources

    for _, path in supported_sources:
        assert path.name in service_info.available_sources
