import pytest
from unittest.mock import Mock

from langchain_core.documents import Document
from ragas import SingleTurnSample
from ragas.testset import TestsetGenerator, Testset, TestsetSample

from src.core.exceptions import BadRequestError, ServiceError
from src.core.paths import paths
from src.services.model_registry.service import ModelRegistryService
from src.services.testset.service import TestsetService
from src.services.vectorstore.service import VectorstoreService


def test_build_ragas_generator_returns_testset_generator():
    service = TestsetService(
        model_registry_service=Mock(spec=ModelRegistryService),
        vectorstore_service=Mock(spec=VectorstoreService),
    )

    generator = service._build_ragas_generator(
        generator_llm=service.model_registry_service.generation_llm,
        generator_embeddings=(
            service.model_registry_service.generation_embeddings
        ),
    )

    assert isinstance(generator, TestsetGenerator)


def test_run_generator_ollama_is_unavailable_raises_service_error():
    generator_mock = Mock(spec=TestsetGenerator)
    generator_mock.generate_with_chunks.side_effect = ConnectionError()

    service = TestsetService(
        model_registry_service=Mock(spec=ModelRegistryService),
        vectorstore_service=Mock(spec=VectorstoreService),
    )

    with pytest.raises(ServiceError) as error:
        service._run_generator(
            generator=generator_mock,
            chunks=[
                Document(page_content="content_a"),
                Document(page_content="content_b"),
            ],
            testset_size=10,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "LLM/embeddings provider is unavailable"
    assert error.value.code == "OLLAMA_UNAVAILABLE"


def test_run_generator_testset_not_created_raises_bad_request():
    generator_mock = Mock(spec=TestsetGenerator)
    generator_mock.generate_with_chunks.side_effect = Exception()

    service = TestsetService(
        model_registry_service=Mock(spec=ModelRegistryService),
        vectorstore_service=Mock(spec=VectorstoreService),
    )

    with pytest.raises(BadRequestError) as error:
        service._run_generator(
            generator=generator_mock,
            chunks=[
                Document(page_content="content_a"),
                Document(page_content="content_b"),
            ],
            testset_size=10,
        )

    assert error.value.status_code == 400
    assert error.value.detail == (
        "Testset not created, try with another parameters"
    )
    assert error.value.code == "TESTSET_NOT_CREATED"


def test_run_generator_returns_testset():
    generator_mock = Mock(spec=TestsetGenerator)
    generator_mock.generate_with_chunks.return_value = Mock(spec=Testset)

    service = TestsetService(
        model_registry_service=Mock(spec=ModelRegistryService),
        vectorstore_service=Mock(spec=VectorstoreService),
    )

    testset = service._run_generator(
        generator=generator_mock,
        chunks=[
            Document(page_content="content_a"),
            Document(page_content="content_b"),
        ],
        testset_size=10,
    )

    assert isinstance(testset, Testset)


def test_save_testset_returns_reference_map(tmp_path):
    user_input = "test_user_input"
    reference = "test_reference"

    testset = Testset(
        samples=[TestsetSample(
            eval_sample=SingleTurnSample(
                user_input=user_input,
                response="response",
                reference=reference,
            ),
            synthesizer_name="manual",
        )])

    service = TestsetService(
        model_registry_service=Mock(spec=ModelRegistryService),
        vectorstore_service=Mock(spec=VectorstoreService),
    )

    reference_map = service._save_testset(
        testset=testset,
        path=tmp_path / "test_data.csv"
    )

    assert reference_map is not None
    assert reference_map.get(user_input) == reference


def test_generate_reference_map_index_not_loaded_raises_service_error(
    mocker,
    tmp_path,
):
    mocker.patch.object(paths.data, "test_data", tmp_path)

    vectorstore = Mock(spec=VectorstoreService)
    vectorstore.get_index_chunks.return_value = []

    service = TestsetService(
        model_registry_service=Mock(spec=ModelRegistryService),
        vectorstore_service=vectorstore,
    )

    with pytest.raises(ServiceError) as error:
        service.generate_reference_map(
            path="test_data.csv",
            chunks_range=200,
            testset_size=10,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "index not loaded"
    assert error.value.code == "INDEX_NOT_LOADED"


def test_generate_reference_map_testset_exists_returns_bad_request(
    mocker,
    tmp_path,
):
    mocker.patch.object(paths.data, "test_data", tmp_path)

    testset_name = "definitely_existing_testset_xyz.csv"
    (tmp_path / testset_name).touch()

    vectorstore = Mock(spec=VectorstoreService)
    vectorstore.get_index_chunks.return_value = [
        Document(page_content="content_a"),
        Document(page_content="content_b"),
    ]

    service = TestsetService(
        model_registry_service=Mock(spec=ModelRegistryService),
        vectorstore_service=vectorstore,
    )

    with pytest.raises(BadRequestError) as error:
        service.generate_reference_map(
            path=testset_name,
            chunks_range=200,
            testset_size=10,
        )

    assert error.value.status_code == 400
    assert error.value.detail == f"testset already exists: {testset_name}"
    assert error.value.code == "TESTSET_ALREADY_EXISTS"


def test_generate_reference_map_llm_is_not_ready_raises_service_error(
    mocker,
    tmp_path,
):
    mocker.patch.object(paths.data, "test_data", tmp_path)

    model_registry = Mock(spec=ModelRegistryService)
    model_registry.generation_llm = None

    service = TestsetService(
        model_registry_service=model_registry,
        vectorstore_service=Mock(spec=VectorstoreService),
    )

    with pytest.raises(ServiceError) as error:
        service.generate_reference_map(
            path="definitely_not_existing_testset_xyz.csv",
            chunks_range=200,
            testset_size=10,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "generation LLM is unavailable"
    assert error.value.code == "GENERATION_LLM_NOT_READY"


def test_generate_reference_map_embeddigs_are_not_ready_raises_service_error(
    mocker,
    tmp_path,
):
    mocker.patch.object(paths.data, "test_data", tmp_path)

    model_registry = Mock(spec=ModelRegistryService)
    model_registry.generation_embeddings = None

    service = TestsetService(
        model_registry_service=model_registry,
        vectorstore_service=Mock(spec=VectorstoreService),
    )

    with pytest.raises(ServiceError) as error:
        service.generate_reference_map(
            path="definitely_not_existing_testset_xyz.csv",
            chunks_range=200,
            testset_size=10,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "generation embeddings are unavailable"
    assert error.value.code == "GENERATION_EMBEDDINGS_NOT_READY"
