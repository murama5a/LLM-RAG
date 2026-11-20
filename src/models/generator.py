import yaml
from collections.abc import Iterator
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langfuse.langchain import CallbackHandler

from src.core.exceptions import ServiceError, NotFoundError
from src.core.paths import paths


@lru_cache(maxsize=1)
def _get_handler() -> CallbackHandler:
    return CallbackHandler()


def get_prompt(prompt: str) -> ChatPromptTemplate:
    prompt_path = (paths.data.prompts / prompt).with_suffix('.yaml')

    if not prompt_path.exists():
        raise NotFoundError(
            detail=f"Prompt not found: {prompt}",
            code="PROMPT_NOT_FOUND",
        )

    with open(prompt_path, "r", encoding="utf-8") as f:
        prompts = yaml.safe_load(f)

    return ChatPromptTemplate.from_messages(messages=[
        (msg["role"], msg["content"])
        for msg in prompts["messages"]
    ])


def prepare_messages(
    query: str,
    prompt: str,
    reranked_docs: list[Document],
) -> list[BaseMessage]:
    context = "\n---\n".join(
        doc.page_content for doc in reranked_docs
    )

    return get_prompt(prompt=prompt).format_messages(
        context=context,
        question=query,
    )


def generate_answer(
    llm: ChatOllama,
    query: str,
    reranked_docs: list[Document],
    prompt: str,
    reasoning: bool | None,
) -> AIMessage:
    messages = prepare_messages(
        query=query,
        prompt=prompt,
        reranked_docs=reranked_docs
    )

    try:
        return llm.invoke(
            input=messages,
            config={
                "callbacks": [_get_handler()]
            },
            reasoning=reasoning,
        )
    except ConnectionError:
        raise ServiceError(
            status_code=503,
            detail="Generation LLM provider is unavailable, "
            "try again later",
            code="OLLAMA_UNAVAILABLE",
        )


def stream_answer(
    llm: ChatOllama,
    query: str,
    reranked_docs: list[Document],
    prompt: str,
    reasoning: bool | None,
) -> Iterator[str]:
    messages = prepare_messages(
        query=query,
        prompt=prompt,
        reranked_docs=reranked_docs
    )

    try:
        for chunk in llm.stream(input=messages, reasoning=reasoning):
            if isinstance(chunk.content, str) and chunk.content:
                yield chunk.content
    except ConnectionError:
        raise ServiceError(
            status_code=503,
            detail="Generation LLM provider is unavailable, "
            "try again later",
            code="OLLAMA_UNAVAILABLE",
        )
