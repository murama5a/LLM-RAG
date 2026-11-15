from enum import Enum

from pydantic import BaseModel, ConfigDict, model_serializer


# region /eval/run
class EvalRequest(BaseModel):
    request_id: str
    metrics: list[str] | None = None

    model_config = ConfigDict(extra="forbid")


class EvalMetrics(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    llm_context_precision_with_reference: float | None = None
    context_recall: float | None = None

    @model_serializer
    def ser_model(self) -> dict[str, float]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class EvalResponse(BaseModel):
    request_id: str
    judge_model: str
    evaluated_at: str
    metrics: EvalMetrics
# endregion


# region /eval/experiment
class RunStatus(str, Enum):
    OK = "running"
    FAIL = "not running"


class ExperimentRequest(BaseModel):
    dataset: str | None
    prompt: str | None = None
    metrics: list[str] | None = None

    model_config = ConfigDict(extra="forbid")


class ExperimentResponse(BaseModel):
    status: RunStatus
    started_at: str
    run_name: str | None
# endregion
