from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langfuse.langchain import CallbackHandler
from langchain_ollama import ChatOllama

from config.settings import settings

@lru_cache(maxsize=1)
def _get_handler() -> CallbackHandler:
    return CallbackHandler()


def generate_answer(
        llm: ChatOllama, 
        query: str, 
        reranked_docs : list[Document]
) -> AIMessage:
    context = "\n---\n".join(
        doc.page_content for doc in reranked_docs
    )
    
    messages = settings.get_active_prompt().format_messages(
        context=context, question=query
    )

    return llm.invoke(
        messages,
        config={
            "callbacks": [_get_handler()]
        }
    )

def stream_answer(
    llm: ChatOllama,
    query: str,
    reranked_docs: list[Document],
) -> Iterator[str]:
    context = "\n---\n".join(
        doc.page_content for doc in reranked_docs
    )
    
    messages = settings.get_active_prompt().format_messages(
        context=context, question=query
    )
    
    for chunk in llm.stream(messages):
        if isinstance(chunk.content, str) and chunk.content:
            yield chunk.content