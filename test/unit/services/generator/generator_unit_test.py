import pytest
from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from src.core.exceptions import ServiceError
from src.services.generator.service import GeneratorService
from src.services.model_registry.service import ModelRegistryService


def test_prepare_messages_returns_messages_with_context_and_query(
    prompt_file,
):
    service = GeneratorService(
        model_registry_service=Mock(spec=ModelRegistryService)
    )

    result = service._prepare_messages(
        query="test_question",
        prompt=prompt_file,
        reranked_docs=[Document(page_content="test_context")],
    )

    assert isinstance(result[0], HumanMessage)

    combined = " ".join(m.content for m in result)

    assert "test_question" in combined
    assert "test_context" in combined


def test_generate_answer_llm_is_not_ready_raises_service_error(
    prompt_file,
):
    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.generation_llm = None

    service = GeneratorService(model_registry_service=model_registry_mock)

    with pytest.raises(ServiceError) as error:
        service.generate_answer(
            query="question",
            reranked_docs=[Document(page_content="context")],
            prompt=prompt_file,
            reasoning=False,
        )

    assert error.value.status_code == 503
    assert error.value.detail == "generation LLM is unavailable"
    assert error.value.code == "GENERATION_LLM_NOT_READY"


def test_generate_answer_connection_error_raises_service_error(
    prompt_file,
):
    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.generation_llm.invoke.side_effect = ConnectionError()

    service = GeneratorService(model_registry_service=model_registry_mock)

    with pytest.raises(ServiceError) as error:
        service.generate_answer(
            query="question",
            reranked_docs=[Document(page_content="context")],
            prompt=prompt_file,
            reasoning=False,
        )

    model_registry_mock.generation_llm.invoke.assert_called_once()
    call_kwargs = model_registry_mock.generation_llm.invoke.call_args.kwargs
    assert call_kwargs["reasoning"] is False

    assert error.value.status_code == 503
    assert error.value.detail == "generation LLM provider is unavailable"
    assert error.value.code == "OLLAMA_UNAVAILABLE"


def test_stream_answer_llm_is_not_ready_raises_service_error(
    prompt_file,
):
    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.generation_llm = None

    service = GeneratorService(model_registry_service=model_registry_mock)

    with pytest.raises(ServiceError) as error:
        list(service.stream_answer(
            query="question",
            reranked_docs=[Document(page_content="context")],
            prompt=prompt_file,
            reasoning=False,
        ))

    assert error.value.status_code == 503
    assert error.value.detail == "generation LLM is unavailable"
    assert error.value.code == "GENERATION_LLM_NOT_READY"


def test_stream_answer_connection_error_raises_service_error(
    prompt_file,
):
    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.generation_llm.stream.side_effect = ConnectionError()

    service = GeneratorService(model_registry_service=model_registry_mock)

    with pytest.raises(ServiceError) as error:
        list(service.stream_answer(
            query="question",
            reranked_docs=[Document(page_content="context")],
            prompt=prompt_file,
            reasoning=False,
        ))

    model_registry_mock.generation_llm.stream.assert_called_once()
    call_kwargs = model_registry_mock.generation_llm.stream.call_args.kwargs
    assert call_kwargs["reasoning"] is False

    assert error.value.status_code == 503
    assert error.value.detail == "generation LLM provider is unavailable"
    assert error.value.code == "OLLAMA_UNAVAILABLE"
