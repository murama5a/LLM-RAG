import pytest
from unittest.mock import Mock

from langchain_core.documents import Document
from langchain_ollama import ChatOllama

from src.core.settings import settings
from src.core.exceptions import ServiceError
from src.models.generator import (
    generate_answer, 
    prepare_messages, 
    stream_answer,
)


def test_prepare_messages_returns_messages_with_context_and_query():
    result = prepare_messages(
        query="test_question",
        prompt=settings.active_prompt, 
        reranked_docs=[Document(page_content="test_context")],
    )

    assert len(result) > 0

    combined = " ".join(m.content for m in result)

    assert "test_question" in combined
    assert "test_context" in combined

def test_generate_answer_connection_error_raises_service_error():
    mock_llm = Mock(spec=ChatOllama)
    mock_llm.invoke.side_effect = ConnectionError()

    with pytest.raises(ServiceError) as error:
        generate_answer(
            llm=mock_llm, 
            query="question", 
            reranked_docs=[Document(page_content="context")],
            prompt=settings.active_prompt,
        )

    assert error.value.status_code == 503
    assert error.value.detail == (
        "Generation LLM provider is unavailable, try again later"
    )
    assert error.value.code == "OLLAMA_UNAVAILABLE"

def test_stream_answer_connection_error_raises_service_error():
    mock_llm = Mock(spec=ChatOllama)
    mock_llm.stream.side_effect = ConnectionError()

    with pytest.raises(ServiceError) as error:
        list(stream_answer(
            llm=mock_llm, 
            query="question", 
            reranked_docs=[Document(page_content="context")],
            prompt=settings.active_prompt,
        ))

    assert error.value.status_code == 503
    assert error.value.detail == (
        "Generation LLM provider is unavailable, try again later"
    )
    assert error.value.code == "OLLAMA_UNAVAILABLE"
