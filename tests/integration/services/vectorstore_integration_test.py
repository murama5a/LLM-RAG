import pytest

from langchain_classic.embeddings.fake import FakeEmbeddings
from langchain_core.documents import Document

from src.core.exceptions import ServiceError
from src.core.paths import paths
from src.services.ingestion.schemas import IngestionData
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.services.vectorstore.service import VectorstoreService


def test_build_load_and_get_chunks(tmp_path, mocker):
    mocker.patch.object(paths.service, "vectorstore", tmp_path)

    mocker.patch.object(
        ModelRegistryService,
        "_get_available_ollama_models",
        return_value=[]
    )

    mocker.patch.object(
        ModelRegistryService,
        "generation_embeddings",
        new_callable=mocker.PropertyMock,
        return_value=FakeEmbeddings(size=128)
    )

    ingestion_data = IngestionData(
        chunks=[
            Document(page_content="content_a"),
            Document(page_content="content_b"),
        ],
        sources_info={"file1.pdf": 10},
        failed_sources_info={},
        total_pages=10,
    )

    mocker.patch.object(
        IngestionService,
        "load_and_chunk_sources",
        return_value=ingestion_data
    )

    service = VectorstoreService(
        ingestion_service=IngestionService(),
        model_registry_service=ModelRegistryService(),
    )

    service.build_index(
        chunk_size=1000,
        chunk_overlap=200,
    )

    assert (tmp_path / "index.faiss").exists()
    assert (tmp_path / "index.pkl").exists()

    service._index = None
    service.load_index()
    assert service._index is not None

    chunks = service.get_index_chunks()
    assert len(chunks) == 2
    assert {c.page_content for c in chunks} == {"content_a", "content_b"}


def test_load_index_corrupted_file_returns_service_error(tmp_path, mocker):
    mocker.patch.object(paths.service, "vectorstore", tmp_path)

    (tmp_path / "index.faiss").write_bytes(b"garbage")
    (tmp_path / "index.pkl").write_bytes(b"garbage")

    mocker.patch.object(
        ModelRegistryService,
        "_get_available_ollama_models",
        return_value=[]
    )

    mocker.patch.object(
        ModelRegistryService,
        "generation_embeddings",
        new_callable=mocker.PropertyMock,
        return_value=FakeEmbeddings(size=128)
    )

    service = VectorstoreService(
        ingestion_service=IngestionService(),
        model_registry_service=ModelRegistryService(),
    )

    with pytest.raises(ServiceError) as error:
        service.load_index()

    assert error.value.status_code == 503
    assert error.value.detail == "unable to load index, rebuild is required"
    assert error.value.code == "INDEX_NOT_LOADED"
