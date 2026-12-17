import pytest
from unittest.mock import Mock

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_classic.embeddings import CacheBackedEmbeddings

from src.core.exceptions import ServiceError
from src.core.paths import paths
from src.services.ingestion.schemas import IngestionData
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.services.vectorstore.schemas import VectorstoreData
from src.services.vectorstore.service import VectorstoreService


def test_get_version_returns_version(mocker):
    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    mocker.patch(
        "src.services.vectorstore.service.version",
        side_effect=Exception()
    )

    actual_version = service._get_version()

    assert actual_version == "unknown"


@pytest.mark.parametrize(
    "index_file, pkl_file, index_exists",
    [
        ("index.faiss", "index.pkl", True),
        ("index.faiss", None, False),
        (None, "index.pkl", False),
        (None, None, False),
    ],
    ids=[
        "faiss_pkl",
        "faiss_no_pkl",
        "no_faiss_pkl",
        "no_faiss_no_pkl",
    ]
)
def test_index_exists(
    index_file,
    pkl_file,
    index_exists,
    tmp_path,
    mocker,
):
    mocker.patch.object(paths.service, "vectorstore", tmp_path)

    if index_file:
        (tmp_path / index_file).touch()
    if pkl_file:
        (tmp_path / pkl_file).touch()

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    assert service._index_exists() == index_exists


def test_construct_index_returns_service_error(mocker):
    mocker.patch.object(
        FAISS,
        "from_documents",
        side_effect=Exception("index construction fails")
    )

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(ServiceError) as error:
        service._construct_index(
            chunks=[
                Document(page_content="content_a"),
                Document(page_content="content_b"),
            ],
            generation_embeddings=Mock(spec=CacheBackedEmbeddings),
        )

    assert error.value.status_code == 503
    assert error.value.detail == (
        "unable to build the index, "
        "try to change chunking settings or load another docs"
    )
    assert error.value.code == "INDEX_NOT_BUILT"


def test_construct_index_ollama_is_unavailable_raises_connection_error(
    mocker,
):
    error_message = "ollama is unavailable"

    mocker.patch.object(
        FAISS,
        "from_documents",
        side_effect=ConnectionError(error_message)
    )

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(ConnectionError) as error:
        service._construct_index(
            chunks=[
                Document(page_content="content_a"),
                Document(page_content="content_b"),
            ],
            generation_embeddings=Mock(spec=CacheBackedEmbeddings),
        )

    assert str(error.value) == error_message


def test_construct_index_returns_index(mocker):
    index_mock = Mock(spec=FAISS)

    mocker.patch.object(
        FAISS,
        "from_documents",
        return_value=index_mock
    )

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    index = service._construct_index(
        chunks=[
            Document(page_content="content_a"),
            Document(page_content="content_b"),
        ],
        generation_embeddings=Mock(spec=CacheBackedEmbeddings),
    )

    assert index is index_mock


def test_get_index_chunks_returns_chunks_list():
    chunks = [
        Document(page_content="content_a"),
        Document(page_content="content_b"),
    ]

    docstore_ids = ["id_0", "id_1"]

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )
    service._index = Mock(spec=FAISS)

    service._index.index_to_docstore_id = {
        0: docstore_ids[0],
        1: docstore_ids[1],
    }

    service._index.get_by_ids.return_value = [chunks[0], None, chunks[1]]

    result = service.get_index_chunks()

    service._index.get_by_ids.assert_called_once_with(docstore_ids)
    assert result == chunks


def test_get_index_chunks_no_index_returns_empty_chunks_list():
    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )
    service._index = None

    result = service.get_index_chunks()

    assert result == []


def test_load_index_embeddings_are_not_ready_returns_service_error():
    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.generation_embeddings = None

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=model_registry_mock,
    )

    with pytest.raises(ServiceError) as error:
        service.load_index()

    assert error.value.status_code == 503
    assert error.value.detail == "generation embeddings are unavailable"
    assert error.value.code == "GENERATION_EMBEDDINGS_NOT_READY"


def test_load_index_faiss_index_not_exists_returns_service_error(mocker):
    mocker.patch.object(
        VectorstoreService,
        "_index_exists",
        return_value=False
    )

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(ServiceError) as error:
        service.load_index()

    assert error.value.status_code == 503
    assert error.value.detail == "index not exists, rebuild is required"
    assert error.value.code == "INDEX_NOT_EXISTS"


def test_load_index_loading_local_index_fails_returns_service_error(mocker):
    mocker.patch.object(
        VectorstoreService,
        "_index_exists",
        return_value=True
    )

    mocker.patch.object(
        FAISS,
        "load_local",
        side_effect=Exception("index is broken")
    )

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    with pytest.raises(ServiceError) as error:
        service.load_index()

    assert error.value.status_code == 503
    assert error.value.detail == "unable to load index, rebuild is required"
    assert error.value.code == "INDEX_NOT_LOADED"


def test_load_index_loads_local_index(mocker):
    index_mock = Mock(spec=FAISS)
    embeddings_mock = Mock(spec=CacheBackedEmbeddings)

    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.generation_embeddings = embeddings_mock

    mocker.patch.object(
        VectorstoreService,
        "_index_exists",
        return_value=True
    )

    load_local_mocker = mocker.patch.object(
        FAISS,
        "load_local",
        return_value=index_mock
    )

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=model_registry_mock,
    )

    service.load_index()

    load_local_mocker.assert_called_once_with(
        folder_path=str(paths.service.vectorstore),
        embeddings=embeddings_mock,
        allow_dangerous_deserialization=True,
    )

    assert service._index is index_mock


def test_build_index_embeddings_are_not_ready_returns_service_error():
    ingestion_mock = Mock(spec=IngestionService)

    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.generation_embeddings = None

    service = VectorstoreService(
        ingestion_service=ingestion_mock,
        model_registry_service=model_registry_mock,
    )

    with pytest.raises(ServiceError) as error:
        service.build_index(
            chunk_size=1000,
            chunk_overlap=200,
            batch_size=None,
        )

    ingestion_mock.load_and_chunk_sources.assert_not_called()

    assert error.value.status_code == 503
    assert error.value.detail == "generation embeddings are unavailable"
    assert error.value.code == "GENERATION_EMBEDDINGS_NOT_READY"


def test_build_index_constructing_index_fails_returns_service_error(mocker):
    embeddings_mock = Mock(spec=CacheBackedEmbeddings)

    ingestion_data = IngestionData(
        chunks=[
            Document(page_content="content_a"),
            Document(page_content="content_b"),
        ],
        sources_info={"file1.pdf": 10},
        total_pages=10,
        failed_sources_info={},
    )

    ingestion_mock = Mock(spec=IngestionService)
    ingestion_mock.load_and_chunk_sources.return_value = ingestion_data

    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.generation_embeddings = embeddings_mock

    mocker.patch.object(
        FAISS,
        "from_documents",
        side_effect=Exception("index construction fails")
    )

    service = VectorstoreService(
        ingestion_service=ingestion_mock,
        model_registry_service=model_registry_mock,
    )

    with pytest.raises(ServiceError) as error:
        service.build_index(
            chunk_size=1000,
            chunk_overlap=200,
            batch_size=None,
        )

    assert error.value.status_code == 503
    assert error.value.detail == (
        "unable to build the index, "
        "try to change chunking settings or load another docs"
    )
    assert error.value.code == "INDEX_NOT_BUILT"


def test_build_index_ollama_is_unavailable_returns_service_error(mocker):
    embeddings_mock = Mock(spec=CacheBackedEmbeddings)

    ingestion_mock = Mock(spec=IngestionService)

    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.generation_embeddings = embeddings_mock

    mocker.patch.object(
        IngestionService,
        "load_and_chunk_sources",
        return_value=IngestionData(
            chunks=[
                Document(page_content="content_a"),
                Document(page_content="content_b"),
            ],
            sources_info={"file1.pdf": 10},
            total_pages=10,
            failed_sources_info={},
        )
    )

    mocker.patch.object(
        VectorstoreService,
        "_construct_index",
        side_effect=ConnectionError()
    )

    service = VectorstoreService(
        ingestion_service=ingestion_mock,
        model_registry_service=model_registry_mock,
    )

    with pytest.raises(ServiceError) as error:
        service.build_index(
            chunk_size=1000,
            chunk_overlap=200,
            batch_size=None,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "embeddings provider is unavailable"
    assert error.value.code == "OLLAMA_UNAVAILABLE"


def test_build_index_default_batch_size_returns_vectorstore_data(mocker):
    index_mock = Mock(spec=FAISS)
    embeddings_mock = Mock(spec=CacheBackedEmbeddings)

    ingestion_data = IngestionData(
        chunks=[
            Document(page_content="content_a"),
            Document(page_content="content_b"),
        ],
        sources_info={"file1.pdf": 10},
        total_pages=10,
        failed_sources_info={},
    )

    ingestion_mock = Mock(spec=IngestionService)
    ingestion_mock.load_and_chunk_sources.return_value = ingestion_data

    model_registry_mock = Mock(spec=CacheBackedEmbeddings)
    model_registry_mock.generation_embeddings = embeddings_mock

    construct_index_mocker = mocker.patch.object(
        VectorstoreService,
        "_construct_index",
        return_value=index_mock
    )

    service = VectorstoreService(
        ingestion_service=ingestion_mock,
        model_registry_service=model_registry_mock,
    )

    chunk_size = 1000
    chunk_overlap = 200

    vectorstore_data = service.build_index(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        batch_size=None,
    )

    ingestion_mock.load_and_chunk_sources.assert_called_once_with(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    construct_index_mocker.assert_called_once_with(
        chunks=ingestion_data.chunks,
        generation_embeddings=embeddings_mock,
    )

    assert service._index is index_mock

    assert isinstance(vectorstore_data, VectorstoreData)

    assert vectorstore_data.index is index_mock
    assert vectorstore_data.ingestion_data is ingestion_data


def test_build_index_batch_size_specified_returns_vectorstore_data(mocker):
    index_mock = Mock(spec=FAISS)
    embeddings_mock = Mock(spec=CacheBackedEmbeddings)

    ingestion_data = IngestionData(
        chunks=[
            Document(page_content="content_a"),
            Document(page_content="content_b"),
        ],
        sources_info={"file1.pdf": 10},
        total_pages=10,
        failed_sources_info={},
    )

    ingestion_mock = Mock(spec=IngestionService)
    ingestion_mock.load_and_chunk_sources.return_value = ingestion_data

    model_registry_mock = Mock(spec=ModelRegistryService)
    mocker.patch.object(
        ModelRegistryService,
        "generation_embeddings",
        new_callable=mocker.PropertyMock
    )
    (
        model_registry_mock.create_generation_embeddings.return_value
    ) = embeddings_mock

    construct_index_mocker = mocker.patch.object(
        VectorstoreService,
        "_construct_index",
        return_value=index_mock
    )

    service = VectorstoreService(
        ingestion_service=ingestion_mock,
        model_registry_service=model_registry_mock,
    )

    chunk_size = 1000
    chunk_overlap = 200
    batch_size = 64

    vectorstore_data = service.build_index(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        batch_size=batch_size,
    )

    model_registry_mock.generation_embeddings.assert_not_called()

    model_registry_mock.create_generation_embeddings.assert_called_once_with(
        batch_size=batch_size,
    )

    ingestion_mock.load_and_chunk_sources.assert_called_once_with(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    construct_index_mocker.assert_called_once_with(
        chunks=ingestion_data.chunks,
        generation_embeddings=embeddings_mock,
    )

    assert service._index is index_mock

    assert isinstance(vectorstore_data, VectorstoreData)

    assert vectorstore_data.index is index_mock
    assert vectorstore_data.ingestion_data is ingestion_data


@pytest.mark.parametrize(
    "index_exists, chunks, index_loaded",
    [
        (False, [], False),
        (True, [], False),
        (True, [Document(page_content="content_a")], True),
    ],
    ids=[
        "index_not_exists",
        "index_exists_not_loaded",
        "index_exists_and_loaded",
    ]
)
def test_info_returns_info(
    mocker,
    index_exists,
    chunks,
    index_loaded,
):
    mocker.patch.object(
        VectorstoreService,
        "_index_exists",
        return_value=index_exists
    )

    mocker.patch.object(
        VectorstoreService,
        "get_index_chunks",
        return_value=chunks
    )

    service = VectorstoreService(
        ingestion_service=Mock(spec=IngestionService),
        model_registry_service=Mock(spec=ModelRegistryService),
    )
    service._index = Mock(spec=FAISS) if index_loaded else None

    vectorstore_info = service.info()

    assert vectorstore_info.type == "FAISS"

    assert isinstance(vectorstore_info.version, str)
    assert vectorstore_info.version != ""

    assert vectorstore_info.index_exists == index_exists
    assert vectorstore_info.index_is_loaded == index_loaded
    assert vectorstore_info.total_chunks == len(chunks)
