import pytest
from unittest.mock import Mock

from langchain_core.documents import Document
from ragas import SingleTurnSample
from ragas.testset import TestsetGenerator, Testset, TestsetSample

from src.core.exceptions import BadRequestError, ServiceError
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
