from collections.abc import Iterator
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage
from langchain_ollama import ChatOllama
from langfuse.langchain import CallbackHandler

from src.core.exceptions import ServiceError
from src.core.settings import settings


@lru_cache(maxsize=1)
def _get_handler() -> CallbackHandler:
    return CallbackHandler()

def set_active_prompt(
    query: str, 
    reranked_docs: list[Document],
) -> list[BaseMessage]:
    context = "\n---\n".join(
        doc.page_content for doc in reranked_docs
    )
        
    return settings.get_active_prompt().format_messages(
        context=context, 
        question=query,
    )

def generate_answer(
    llm: ChatOllama, 
    query: str, 
    reranked_docs: list[Document],
) -> AIMessage:
    messages = set_active_prompt(query, reranked_docs)

    try:
        return llm.invoke(
            messages,
            config={
                "callbacks": [_get_handler()]
            },
        )
    except ConnectionError:
        raise ServiceError(
            status_code=503,
            detail="Generation LLM provider is unavailable, " \
            "try again later",
             code="OLLAMA_UNAVAILABLE",
        )

def stream_answer(
    llm: ChatOllama,
    query: str,
    reranked_docs: list[Document],
) -> Iterator[str]:
    messages = set_active_prompt(query, reranked_docs)

    try:
        for chunk in llm.stream(messages):
            if isinstance(chunk.content, str) and chunk.content:
                yield chunk.content
    except ConnectionError:
        raise ServiceError(
            status_code=503,
            detail="Generation LLM provider is unavailable, " \
            "try again later",
                code="OLLAMA_UNAVAILABLE",
        )
