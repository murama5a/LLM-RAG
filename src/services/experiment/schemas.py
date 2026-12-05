from dataclasses import dataclass

from langfuse._client.datasets import DatasetClient
from langfuse.experiment import EvaluatorFunction, TaskFunction


@dataclass
class ExperimentData:
    dataset: DatasetClient
    run_name: str
    task: TaskFunction
    evaluators: list[EvaluatorFunction]
