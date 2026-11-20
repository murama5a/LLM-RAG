import uuid

from src.evaluation.evaluator import get_metrics
from src.evaluation.experiments.experiment import (
    get_or_create_dataset,
    make_rag_task,
    make_ragas_evaluator,
)
from src.models.generator import get_prompt
from src.services.eval.experiment.schemas import ExperimentData
from src.services.eval.run.service import EvalService
from src.services.rag.service import RagService


class ExperimentService:
    def __init__(
        self,
        rag_service: RagService,
        eval_service: EvalService,
    ):
        self.rag_service = rag_service
        self.eval_service = eval_service

    def _validate_prompt(self, prompt: str | None) -> None:
        if prompt is None:
            return
        get_prompt(prompt=prompt)

    def prepare_experiment_data(
        self,
        dataset_name: str,
        requested_metrics: list[str] | None,
        prompt: str | None,
        reasoning: bool | None,
    ):
        self._validate_prompt(prompt=prompt)

        dataset = get_or_create_dataset(dataset_name=dataset_name)

        metrics = get_metrics(
            eval_llm=self.eval_service.eval_llm,
            eval_embeddings=self.eval_service.eval_embeddings,
            requested_metrics=requested_metrics,
        )

        rag_task = make_rag_task(
            rag_service=self.rag_service,
            prompt=prompt,
            reasoning=reasoning,
        )

        ragas_evaluators = [make_ragas_evaluator(metric) for metric in metrics]

        run_id = uuid.uuid4()

        return ExperimentData(
            dataset=dataset,
            run_name=f"lf_run--{run_id}",
            task=rag_task,
            evaluators=ragas_evaluators
        )
