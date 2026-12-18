import uuid

import structlog

from src.api.v1.dto.query import TimingBreakdown
from src.core.enums import ChunkRelevancyIndex
from src.core.exceptions import NotFoundError
from src.core.settings import settings
from src.pipelines.rag.schemas import RagData
from src.services.evaluation.schemas import EvaluationData
from src.services.evaluation.service import EvaluationService
from src.services.generator.service import GeneratorService
from src.services.retrieval.service import RetrievalService

logger = structlog.get_logger(__name__)


class RagPipeline:
    def __init__(
        self,
        retrieval_service: RetrievalService,
        generator_service: GeneratorService,
        evaluation_service: EvaluationService,
    ):
        self.retrieval_service = retrieval_service
        self.generator_service = generator_service
        self.evaluation_service = evaluation_service

    def run(
        self,
        question: str,
        top_k_retrieve: int,
        top_k_final: int,
        reasoning: bool | None = None,
        prompt: str | None = None,
    ) -> RagData:
        """
        Запускает RAG-пайплайн: retrieval → фильтрация → генерация

        Если retrieval вернул только нерелевантные чанки (max reranker_score 
        ниже ``low_threshold``), LLM не вызывается и возвращается 
        фиксированный ответ: "В контексте нет ответа."

        Args:
            question: вопрос пользователя
            top_k_retrieve: количество возвращаемых чанков из векторного 
            хранилища
            top_k_final: количество возвращаемых чанков после дополнительной 
            фильтрации при помощи реранкера
            reasoning: флаг reasoning для LLM, значение по умолчанию: ``None``
            prompt: имя файла промпта (при значении по умолчанию ``None`` 
            будет загружен промпт, указанный в ``settings.active_prompt``)

        Returns:
            ``RagData`` с ответом, контекстом, таймингами и индексом 
            релевантности чанков: при отказе ``generation_ms=0``, 
            ``answer="В контексте нет ответа."``, ``chunk_relevancy=low``

        Raises:
            ServiceError: если не загружен индекс, недоступен провайдер 
            LLM/эмбеддингов (``OLLAMA_UNAVAILABLE``) или недоступен 
            реранкер (``CROSS_ENCODER_NOT_READY``)

        Note:
            Вызывает ``GeneratorService.generate_answer`` (тратит токены LLM) 
            и создаёт трейс в Langfuse (если ``generation_llm`` доступна)
        """
        active_prompt = prompt or settings.active_prompt

        logger.info(
            "query.started",
            question=question,
            top_k_retrieve=top_k_retrieve,
            top_k_final=top_k_final,
            reasoning=False if reasoning is None else reasoning,
            prompt=active_prompt,
        )

        retrieval_data = (
            self.retrieval_service.retrieve_top_k_reranked_chunks(
                query=question,
                k_retrieved=top_k_retrieve,
                top_k_reranked=top_k_final,
            )
        )

        sorted_chunks = retrieval_data.docs
        max_score = sorted_chunks[0].metadata.get("reranker_score", 0.0)

        request_id = f"lc_run--{uuid.uuid4()}-0"

        low_threshold = settings.reranking.low_threshold

        if max_score < low_threshold:
            logger.info(
                "query.refused",
                retrieval_ms=retrieval_data.retrieval_ms,
                reranking_ms=retrieval_data.reranking_ms,
                total_ms=retrieval_data.total_ms,
                max_score=max_score,
                threshold=low_threshold,
                chunk_relevancy="low",
            )

            return RagData(
                request_id=request_id,
                answer="В контексте нет ответа.",
                contexts=[doc.page_content for doc in sorted_chunks],
                docs=sorted_chunks,
                timings=TimingBreakdown(
                    retrieval_ms=retrieval_data.retrieval_ms,
                    reranking_ms=retrieval_data.reranking_ms,
                    total_ms=retrieval_data.total_ms,
                ),
                chunk_relevancy=ChunkRelevancyIndex.LOW,
            )

        strong_sources = [
            doc for doc in sorted_chunks
            if doc.metadata.get("reranker_score", 0.0)
            >= settings.reranking.strong_threshold
        ]

        if strong_sources:
            borderline = [
                doc for doc in sorted_chunks
                if doc.metadata["reranker_score"]
                >= settings.reranking.borderline_threshold
                and doc not in strong_sources
            ]

            context_docs = (strong_sources + borderline)[:top_k_final]

            relevancy_index = ChunkRelevancyIndex.HIGH
        else:
            context_docs = [
                doc for doc in sorted_chunks
                if doc.metadata["relative_score"]
                >= settings.reranking.relative_threshold
            ][:top_k_final]

            relevancy_index = ChunkRelevancyIndex.MEDIUM

        generation_data = self.generator_service.generate_answer(
            query=question,
            reranked_docs=context_docs,
            prompt=active_prompt,
            reasoning=reasoning,
        )

        total_ms = retrieval_data.total_ms + generation_data.total_ms

        logger.info(
            "query.completed",
            llm_run_id=generation_data.response.id or request_id,
            retrieval_ms=retrieval_data.retrieval_ms,
            reranking_ms=retrieval_data.reranking_ms,
            prompt_ms=generation_data.prompt_ms,
            generation_ms=generation_data.generation_ms,
            total_ms=total_ms,
            chunk_relevancy=relevancy_index.value,
        )

        return RagData(
            request_id=generation_data.response.id or request_id,
            answer=str(generation_data.response.content),
            contexts=[doc.page_content for doc in context_docs],
            docs=context_docs,
            timings=TimingBreakdown(
                retrieval_ms=retrieval_data.retrieval_ms,
                reranking_ms=retrieval_data.reranking_ms,
                prompt_ms=generation_data.prompt_ms,
                generation_ms=generation_data.generation_ms,
                total_ms=total_ms,
            ),
            chunk_relevancy=relevancy_index,
        )

    async def run_evaluation(
        self,
        evaluated_data: dict[str, str] | None,
        metrics: list[str] | None,
    ) -> EvaluationData:
        """
            Запускает оценку сгенерированного ответа на вопрос при помощи 
            RAGAS на основе выбранного набора метрик

            Args:
                evaluated_data: данные для оценки (вопрос, ответ, контекст, 
                референс, ``trace_id``) для запроса с уникальным значением 
                ``request_id`` (``None`` если ``request_id`` не найден в 
                буфере) 
                metrics: набор метрик, согласно которым должна быть 
                произведена оценка ответа на вопрос (при значении по 
                умолчанию ``None`` выбирается полный набор доступных для 
                оценки метрик)

            Returns:
                ``EvaluationData`` со значениями оценок согласно выбранным 
                метрикам и Langfuse ``trace_id``

            Raises:
                NotFoundError: если данные для оценки отсутствуют
                ServiceError: если LLM и/или эмбеддинги недоступны, а также 
                если RAGAS не смог посчитать оценки (``SCORING_ERROR``)
                BadRequestError: если среди данных для оценки отсутствуют 
                референс (``REFERENCE_REQUIRED``) или Langfuse ``trace_id`` ( 
                ``TRACE_ID_MISSING``), а также если указанные в запросе 
                значения метрик не распознаны (``METRICS_NOT_RECOGNIZED``)
        """
        if evaluated_data is None:
            raise NotFoundError(
                detail="request with the provided ID not found",
                code="REQUEST_ID_NOT_FOUND",
            )

        return await self.evaluation_service.run_evaluation(
            metrics=metrics,
            evaluated_data=evaluated_data,
        )
