import pytest
from unittest.mock import Mock

from src.core.dependencies import get_vectorstore_service
from src.services.ingestion.schemas import IngestionData
from src.services.vectorstore.schemas import VectorstoreData
from src.services.vectorstore.service import VectorstoreService


@pytest.mark.parametrize(
    "sources_info, failed_sources_info",
    [
        ({"source_1": 10}, {"failed_source_1": "parsing error"}),
        ({"source_1": 10}, None),
    ],
    ids=[
        "response_with_skipped_sources",
        "response_with_no_skipped_sources",
    ],
)
def test_index_rebuild_success_returns_200(
    unit_client,
    sources_info,
    failed_sources_info,
):
    chunks = [Mock(), Mock()]
    total_chunks = len(chunks)

    ingestion_data = IngestionData(
        chunks=chunks,
        total_pages=10,
        sources_info=sources_info,
        failed_sources_info=failed_sources_info,
    )

    mock_service = Mock(spec=VectorstoreService)
    mock_service.info.return_value.total_chunks = total_chunks
    mock_service.build_index.return_value = VectorstoreData(
        index=Mock(),
        ingestion_data=ingestion_data,
    )

    unit_client.app.dependency_overrides[
        get_vectorstore_service
    ] = lambda: mock_service

    response = unit_client.post(
        url="/api/v1/index/rebuild",
        json={
            "batch_size": 64,
            "chunk_size": 1000,
            "chunk_overlap": 200,
        }
    )

    assert response.status_code == 200
    data = response.json()

    assert data.get("status") == "rebuilt"
    assert data.get("total_chunks") == total_chunks
    assert data.get("total_pages_loaded") == ingestion_data.total_pages
    assert data.get("loaded_sources") == ingestion_data.sources_info
    assert data.get("skipped_sources") == ingestion_data.failed_sources_info
