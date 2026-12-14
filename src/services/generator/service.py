import time
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langfuse.langchain import CallbackHandler

from src.core.exceptions import ServiceError
from src.core.prompts.loader import load_prompt
from src.services.generator.schemas import GenerationData
from src.services.model_registry.service import ModelRegistryService


@lru_cache(maxsize=1)
def _get_handler() -> CallbackHandler:
    return CallbackHandler()


class GeneratorService:
    def __init__(
        self,
        model_registry_service: ModelRegistryService,
    ):
        self.model_registry_service = model_registry_service

    def _prepare_messages(
        self,
        query: str,
        prompt: str,
        reranked_docs: list[Document],
    ) -> list[BaseMessage]:
        context = "\n---\n".join(
            doc.page_content for doc in reranked_docs
        )

        return load_prompt(prompt=prompt).format_messages(
            context=context,
            question=query,
        )

    def generate_answer(
        self,
        query: str,
        reranked_docs: list[Document],
        prompt: str,
        reasoning: bool | None,
    ) -> GenerationData:
        llm = self.model_registry_service.generation_llm

        if llm is None:
            raise ServiceError(
                503,
                "generation LLM is unavailable",
                "GENERATION_LLM_NOT_READY",
            )

        start = time.perf_counter()

        messages = self._prepare_messages(
            query=query,
            prompt=prompt,
            reranked_docs=reranked_docs,
        )

        prompt_ms = round((time.perf_counter() - start) * 1000)

        try:
            start = time.perf_counter()

            response = llm.invoke(
                input=messages,
                config={
                    "callbacks": [_get_handler()]
                },
                reasoning=reasoning,
            )

            generation_ms = round((time.perf_counter() - start) * 1000)
        except ConnectionError:
            raise ServiceError(
                status_code=503,
                detail="generation LLM provider is unavailable",
                code="OLLAMA_UNAVAILABLE",
            )

        return GenerationData(
            response=response,
            prompt_ms=prompt_ms,
            generation_ms=generation_ms,
            total_ms=prompt_ms + generation_ms,
        )
