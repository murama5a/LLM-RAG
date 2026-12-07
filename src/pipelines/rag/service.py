import uuid

from src.core.exceptions import NotFoundError
from src.core.settings import settings
from src.pipelines.rag.schemas import RagData
from src.services.evaluation.schemas import EvaluationData
from src.services.evaluation.service import EvaluationService
from src.services.generator.service import GeneratorService
from src.services.retrieval.service import RetrievalService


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
        sorted_chunks = self.retrieval_service.retrieve_top_k_reranked_chunks(
            query=question,
            k_retrieved=top_k_retrieve,
            top_k_reranked=top_k_final,
        )

        active_prompt = prompt or settings.active_prompt

        response = self.generator_service.generate_answer(
            query=question,
            reranked_docs=sorted_chunks,
            prompt=active_prompt,
            reasoning=reasoning,
        )

        return RagData(
            request_id=response.id or f"lc_run--{uuid.uuid4()}-0",
            answer=str(response.content),
            contexts=[doc.page_content for doc in sorted_chunks],
            docs=sorted_chunks,
        )

    async def run_evaluation(
        self,
        evaluated_data: dict[str, str] | None,
        metrics: list[str] | None,
    ) -> EvaluationData:
        if evaluated_data is None:
            raise NotFoundError(
                detail="request with the provided ID not found",
                code="REQUEST_ID_NOT_FOUND",
            )

        return await self.evaluation_service.run_evaluation(
            metrics=metrics,
            evaluated_data=evaluated_data,
        )
