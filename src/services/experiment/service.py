import asyncio
from typing import Any
import uuid

import structlog
from langfuse import Evaluation, get_client
from langfuse._client.datasets import DatasetClient
from langfuse.api.commons.errors.not_found_error import (
    NotFoundError as LangfuseNotFoundError
)
from src.core.exceptions import ServiceError
from src.core.locks import operation_lock
from src.core.prompts.loader import load_prompt
from src.core.settings import settings
from src.pipelines.rag.service import RagPipeline
from src.services.experiment.schemas import ExperimentData
from src.services.evaluation.service import EvaluationService
from src.services.model_registry.service import ModelRegistryService
from src.services.testset.utils import load_reference_map
from src.utils.ragas import build_metrics, get_score

logger = structlog.get_logger(__name__)


class ExperimentService:
    def __init__(
        self,
        rag_pipeline: RagPipeline,
        evaluation_service: EvaluationService,
        model_registry_service: ModelRegistryService,
    ):
        self.rag_pipeline = rag_pipeline
        self.evaluation_service = evaluation_service
        self.model_registry_service = model_registry_service

    def _validate_prompt(self, prompt: str | None) -> None:
        if prompt is None:
            return
        load_prompt(prompt=prompt)

    def _get_or_create_dataset(
        self,
        dataset_name: str
    ) -> DatasetClient | None:
        try:
            observer = get_client()
        except ConnectionError as error:
            logger.warning(
                "langfuse.unavailable",
                outcome="failure",
                reason=type(error).__name__,
                detail=str(error),
            )

            observer = None

        if observer is not None:
            try:
                return observer.get_dataset(name=dataset_name)
            except LangfuseNotFoundError:
                pass
            except Exception as error:
                logger.warning(
                    "langfuse.get_dataset",
                    outcome="failure",
                    reason=type(error).__name__,
                    exc_info=True,
                )

                return None

            reference_map = load_reference_map(file_name=dataset_name)

            try:
                observer.create_dataset(name=dataset_name)

                for question, reference in reference_map.items():
                    observer.create_dataset_item(
                        dataset_name=dataset_name,
                        input=question,
                        expected_output=reference,
                    )

                logger.info(
                    "dataset.created",
                    total_items=len(reference_map),
                    dataset_name=dataset_name,
                )

                return observer.get_dataset(dataset_name)
            except Exception as error:
                logger.warning(
                    "langfuse.create_dataset",
                    outcome="failure",
                    reason=type(error).__name__,
                    exc_info=True,
                )

                return None
        else:
            return None

    def _make_ragas_evaluator(self, metric):
        async def evaluator(
            *,
            input: str,
            output: dict[str, Any],
            expected_output=str | None,
            **kwargs
        ) -> Evaluation:
            sample = {
                "user_input": input,
                "retrieved_contexts": output.get("contexts"),
                "response": output.get("answer"),
                "reference": expected_output,
            }

            metric_name = metric.name

            logger.info("evaluation.started", metric=metric_name)

            try:
                score = await get_score(metric=metric, params=sample)

                logger.info("evaluation.completed", metric=metric_name)

                return Evaluation(name=metric.name, value=score)
            except Exception:
                logger.warning(
                    "evaluation.failed",
                    metric=metric_name,
                    exc_info=True,
                )
                raise
        return evaluator

    def _make_rag_task(
        self,
        rag_pipeline: RagPipeline,
        prompt: str | None,
        reasoning: bool | None,
    ):
        def rag_task(*, item, **kwargs) -> dict[str, Any]:
            question = item.input

            rag_data = rag_pipeline.run(
                question=question,
                top_k_retrieve=settings.retrieval.top_k_retrieve,
                top_k_final=settings.reranking.top_k_final,
                reasoning=reasoning,
                prompt=prompt,
            )

            return {
                "answer": rag_data.answer,
                "contexts": rag_data.contexts,
            }
        return rag_task

    def prepare_experiment_data(
        self,
        dataset_name: str,
        requested_metrics: list[str] | None,
        prompt: str | None,
        reasoning: bool | None,
    ) -> ExperimentData:
        """
            Подготавливает данные для запуска эксперимента Langfuse

            Args:
                dataset_name: название датасета
                requested_metrics: набор метрик, согласно которым должна быть 
                произведена оценка сгенерированных ответов (при значении по 
                умолчанию ``None`` выбирается полный набор доступных для 
                оценки метрик)
                prompt: имя файла промпта (при значении по умолчанию ``None`` 
                будет загружен промпт, указанный в ``settings.active_prompt``)
                reasoning: флаг reasoning для LLM, значение по умолчанию 
                ``None`` не переопределяет значение по умолчанию для 
                модели (``reasoning = False``)


            Returns:
                ``ExperimentData`` с датасетом, сгенерированным именем 
                запуска (``experiment--<uuid>``), задачей для генерации 
                ответов и функциями оценки RAGAS 

            Raises:
                NotFoundError: если указанный промпт не найден (
                ``PROMPT_NOT_FOUND``) или тестовый набор для датасета 
                не найден (``TESTSET_NOT_FOUND``)
                ServiceError: если недоступны модель (
                ``EVALUATION_LLM_NOT_READY``), эмбеддинги (
                ``EVALUATION_EMBEDDINGS_NOT_READY``) или Langfuse (
                ``LANGFUSE_UNAVAILABLE``)
                BadRequestError: если указанные в запросе значения метрик 
                не распознаны (``METRICS_NOT_RECOGNIZED``)
        """
        self._validate_prompt(prompt=prompt)

        evaluation_llm = self.model_registry_service.evaluation_llm

        if evaluation_llm is None:
            raise ServiceError(
                503,
                "evaluation LLM is unavailable",
                "EVALUATION_LLM_NOT_READY",
            )

        evaluation_embeddings = (
            self.model_registry_service.evaluation_embeddings
        )

        if evaluation_embeddings is None:
            raise ServiceError(
                503,
                "evaluation embeddings are unavailable",
                "EVALUATION_EMBEDDINGS_NOT_READY",
            )

        metrics = build_metrics(
            eval_llm=evaluation_llm,
            eval_embeddings=evaluation_embeddings,
            requested_metrics=requested_metrics,
        )

        dataset = self._get_or_create_dataset(dataset_name=dataset_name)

        if dataset is None:
            raise ServiceError(
                503,
                "langfuse is unavailable, dataset is not loaded/created",
                "LANGFUSE_UNAVAILABLE",
            )

        rag_task = self._make_rag_task(
            rag_pipeline=self.rag_pipeline,
            prompt=prompt,
            reasoning=reasoning,
        )

        ragas_evaluators = [
            self._make_ragas_evaluator(metric) for metric in metrics
        ]

        run_id = uuid.uuid4()

        return ExperimentData(
            dataset=dataset,
            run_name=f"experiment--{run_id}",
            task=rag_task,
            evaluators=ragas_evaluators,
        )

    async def run_experiment_async(self, dataset, **kwargs) -> None:
        await asyncio.to_thread(operation_lock.acquire)

        try:
            await asyncio.to_thread(dataset.run_experiment, **kwargs)
        finally:
            operation_lock.release()
