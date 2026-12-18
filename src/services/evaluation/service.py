import structlog
from langfuse import get_client, observe
from ragas import SingleTurnSample
from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import InstructorBaseRagasLLM

from src.core.exceptions import BadRequestError, ServiceError
from src.services.evaluation.schemas import EvaluationData
from src.services.model_registry.service import ModelRegistryService
from src.utils.ragas import build_metrics, get_score

logger = structlog.get_logger(__name__)


class EvaluationService:
    def __init__(
        self,
        model_registry_service: ModelRegistryService,
    ):
        self.model_registry_service = model_registry_service

    async def _get_scores(
        self,
        eval_data: SingleTurnSample,
        metrics: list,
    ) -> dict[str, float]:
        sample_dict = eval_data.model_dump(exclude_none=True)
        scores = {}

        for metric in metrics:
            metric_name = metric.name

            logger.info("evaluation.started", metric=metric_name)

            try:
                score = await get_score(metric=metric, params=sample_dict)
                logger.info("evaluation.completed", metric=metric_name)
            except ConnectionError:
                raise
            except Exception:
                logger.warning(
                    "evaluation",
                    outcome="failure",
                    metric=metric_name,
                    exc_info=True,
                )
                raise

            scores[metric_name] = score

        return scores

    @observe(
        as_type="evaluator",
        capture_input=False,
        capture_output=False,
    )
    async def _evaluate_answer(
        self,
        evaluator_llm: InstructorBaseRagasLLM,
        evaluator_embeddings: BaseRagasEmbedding,
        required_metrics: list[str] | None,
        eval_data: SingleTurnSample,
    ) -> dict[str, float]:
        input_data = {
            "judge": getattr(evaluator_llm, "model", None),
            "embeddings": getattr(evaluator_embeddings, "model", None),
            "question": eval_data.user_input,
            "answer": eval_data.response,
            "reference": eval_data.reference,
        }

        try:
            observer = get_client()
            observer.update_current_span(input=input_data)
        except ConnectionError as error:
            logger.warning(
                "langfuse.unavailable",
                outcome="failure",
                reason=type(error).__name__,
                detail=str(error),
            )

            observer = None

        metrics = build_metrics(
            evaluator_llm,
            evaluator_embeddings,
            required_metrics,
        )

        try:
            scores = await self._get_scores(
                eval_data=eval_data,
                metrics=metrics
            )
        except ConnectionError:
            raise ServiceError(
                status_code=503,
                detail="evaluation LLM provider is unavailable",
                code="OLLAMA_UNAVAILABLE",
            )
        except Exception:
            raise ServiceError(
                status_code=503,
                detail="an error occured while calculating scores",
                code="SCORING_ERROR",
            )

        if observer is not None:
            observer.update_current_span(output=scores)

        return scores

    async def run_evaluation(
        self,
        evaluated_data: dict[str, str],
        metrics: list[str] | None,
    ) -> EvaluationData:
        evaluator_llm = self.model_registry_service.evaluation_llm

        if evaluator_llm is None:
            raise ServiceError(
                503,
                "evaluation LLM is unavailable",
                "EVALUATION_LLM_NOT_READY",
            )

        evaluator_embeddings = (
            self.model_registry_service.evaluation_embeddings
        )

        if evaluator_embeddings is None:
            raise ServiceError(
                503,
                "evaluation embeddings are unavailable",
                "EVALUATION_EMBEDDINGS_NOT_READY",
            )

        if not evaluated_data.get("reference"):
            raise BadRequestError(
                detail="no reference exists in the current testset, "
                "reference is required for evaluation",
                code="REFERENCE_REQUIRED",
            )

        trace_id = evaluated_data.get("trace_id")

        if not trace_id:
            raise BadRequestError(
                detail="trace_id is missing in eval buffer",
                code="TRACE_ID_MISSING",
            )

        eval_data = SingleTurnSample(
            user_input=evaluated_data.get("question"),
            response=evaluated_data.get("answer"),
            retrieved_contexts=evaluated_data.get("contexts"),
            reference=evaluated_data.get("reference"),
        )

        scores = await self._evaluate_answer(
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
            required_metrics=metrics,
            eval_data=eval_data,
        )

        return EvaluationData(
            scores=scores,
            trace_id=trace_id,
        )
