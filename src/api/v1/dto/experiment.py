from enum import Enum

from pydantic import BaseModel, ConfigDict


class RunStatus(str, Enum):
    OK = "running"
    FAIL = "not running"


class ExperimentRequest(BaseModel):
    dataset: str | None
    prompt: str | None = None
    reasoning: bool | None = None
    metrics: list[str] | None = None

    model_config = ConfigDict(extra="forbid")


class ExperimentResponse(BaseModel):
    status: RunStatus
    started_at: str
    run_name: str | None
